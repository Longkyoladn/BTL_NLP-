"""Atomic, checksummed epoch checkpoints for the TV2 extractor."""

import hashlib
import io
import os
import pickle
import random
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

CHECKPOINT_VERSION = 1


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write the checksum and payload together so they cannot get out of sync."""
    buffer = io.BytesIO()
    torch.save(state, buffer)
    payload = buffer.getbuffer()
    checksum = hashlib.sha256(payload).hexdigest().encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with temporary:
            temporary.write(checksum + b"\n")
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict[str, Any]:
    with path.open("rb") as file:
        checksum = file.read(65)
        payload = file.read()
    if checksum != hashlib.sha256(payload).hexdigest().encode("ascii") + b"\n":
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    try:
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Invalid checkpoint payload: {path}") from error
    version = state.get("checkpoint_version") if isinstance(state, dict) else None
    if type(version) is not int or version != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version: {path}")
    return state


def rng_state(device: torch.device) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def resume_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    config: dict[str, Any],
    vocabulary: tuple[str, ...],
    fingerprint: str,
    device: torch.device,
) -> tuple[int, int, float | None, float | None]:
    state = load_checkpoint(path)
    old_options = {key: value for key, value in state["config"].items() if key != "epochs"}
    # Older checkpoints used validation BCE and pooled sentence embeddings only.
    for key, default in (
        ("selection_metric", "validation_bce"),
        ("selection_top_k", 5),
        ("selection_token_budget", 120),
        ("use_structural_features", False),
        ("selection_tokenizer", None),
        ("pos_weight_mode", "balanced"),
        ("selection_section_bonus", 0.0),
        ("focal_gamma", 0.0),
    ):
        old_options.setdefault(key, default)
    options = {key: value for key, value in config.items() if key != "epochs"}
    if (
        old_options != options
        or state["vocabulary"] != list(vocabulary)
        or state["data_fingerprint"] != fingerprint
        or state["device_type"] != device.type
        or state["torch_version"] != str(torch.__version__)
        or (state["scaler"] is not None) != scaler.is_enabled()
    ):
        raise ValueError("Checkpoint is incompatible with config, vocabulary, data or runtime")
    if state["epoch"] >= config["epochs"]:
        raise ValueError("Set epochs greater than the completed checkpoint epoch")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler.is_enabled():
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    torch.random.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    return (
        state["epoch"],
        state["global_step"],
        state["best_validation_loss"],
        state.get("best_validation_recall"),
    )

"""Single-GPU fine-tuning with AMP, accumulation and resumable, checksummed checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import GeneratorConfig
from .infer import load_tokenizer
from .training_data import audit_manifest, prepared_split, sha256


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    generator: GeneratorConfig = Field(
        default_factory=lambda: GeneratorConfig(device="cuda", max_new_tokens=512, num_beams=4)
    )
    warm_start_slots: bool = False
    slot_loss_weight: float = Field(default=1.0, ge=1, le=5)
    preview_samples: int = Field(default=0, ge=0)
    epochs: int = Field(default=3, ge=1)
    batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=3e-5, gt=0, allow_inf_nan=False)
    scheduler: Literal["constant", "linear"] = "constant"
    warmup_ratio: float = Field(default=0, ge=0, lt=1)
    early_stopping_patience: int = Field(default=0, ge=0)
    weight_decay: float = Field(default=0.01, ge=0, allow_inf_nan=False)
    max_grad_norm: float = Field(default=1, gt=0, allow_inf_nan=False)
    precision: Literal["fp32", "fp16", "bf16"] = "fp16"
    gradient_checkpointing: bool = True
    seed: int = 42
    save_every_steps: int = Field(default=10, ge=1)


def step_lr(config: TrainConfig, step: int, total: int) -> float:
    """Rate for the next optimizer update, independent of skipped FP16 steps."""
    warmup = min(math.ceil(total * config.warmup_ratio), total)
    if step < warmup:
        return config.learning_rate * (step + 1) / warmup
    if config.scheduler == "linear":
        return config.learning_rate * max(total - step, 0) / max(1, total - warmup)
    return config.learning_rate


def _replace(temp: Path, path: Path) -> None:
    """Retry short-lived Windows file locks without discarding the old checkpoint."""
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            os.replace(temp, path)
            return
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(delay)
    os.replace(temp, path)


def _write_json(path: Path, value: Any) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    _replace(temp, path)


def collate(rows: list[dict[str, Any]], pad_id: int, device: str) -> dict[str, Any]:
    import torch

    width = max(len(r["input_ids"]) for r in rows)
    target_width = max(len(r["labels"]) for r in rows)
    return {
        "input_ids": torch.tensor(
            [r["input_ids"] + [pad_id] * (width - len(r["input_ids"])) for r in rows], device=device
        ),
        "attention_mask": torch.tensor(
            [[1] * len(r["input_ids"]) + [0] * (width - len(r["input_ids"])) for r in rows],
            device=device,
        ),
        "labels": torch.tensor(
            [r["labels"] + [-100] * (target_width - len(r["labels"])) for r in rows], device=device
        ),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    import torch

    temp = path.with_name(path.name + ".tmp")
    torch.save(payload, temp)
    digest = sha256(temp)
    _replace(temp, path)
    _write_json(path.with_suffix(".sha256.json"), {"sha256": digest, "file": path.name})


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load only trusted checkpoints produced by this project, never arbitrary uploads."""
    import torch

    receipt = json.loads(path.with_suffix(".sha256.json").read_text("utf-8"))
    if sha256(path) != receipt["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def verify_export(directory: Path) -> None:
    hashes = json.loads((directory / "SHA256SUMS.json").read_text("utf-8"))
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Invalid model SHA256SUMS.json")
    for name, digest in hashes.items():
        if Path(name).name != name or sha256(directory / name) != digest:
            raise ValueError(f"Export checksum mismatch: {name}")


def slot_weights(config: TrainConfig, model: Any, tokenizer: Any, device: str) -> Any:
    """Extra training loss on structural markers and pointers. Validation stays unweighted."""
    if config.slot_loss_weight == 1:
        return None
    if not config.generator.use_fact_slots:
        raise ValueError("Weighted slot loss requires slots")
    import torch

    from .slots import TOKENS, YEARS

    keys = (*TOKENS, *YEARS) if config.generator.use_year_slots else TOKENS
    vocab = tokenizer.get_vocab()
    weights = torch.ones(model.get_output_embeddings().weight.shape[0], device=device)
    weights[[vocab[k] for k in keys]] = config.slot_loss_weight
    return weights


def train_loop(
    model: Any,
    tokenizer: Any,
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    config: TrainConfig,
    output: Path,
    *,
    experiment: str,
    data_fingerprint: str,
    resume: Path | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Resume at an accumulation boundary, restoring optimizer, RNG and FP16 scaler."""
    import torch

    if not train_rows or not validation_rows:
        raise ValueError("Train and validation must be non-empty")
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer has no pad_token_id")
    device = config.generator.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if config.precision != "fp32" and device != "cuda":
        raise ValueError("FP16/BF16 training requires CUDA; use fp32 for CPU smoke")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU does not support BF16; select fp16")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    model.to(device)
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16

    def autocast() -> Any:
        return torch.autocast(device_type=device, dtype=dtype, enabled=config.precision != "fp32")

    output.mkdir(parents=True, exist_ok=True)
    if not resume and any((output / name).exists() for name in ("last.pt", "best.pt", "run.json")):
        raise ValueError("Run directory already exists; use --resume or a fresh output")
    signature_config = config.model_dump(mode="json", exclude={"epochs", "save_every_steps"})
    total_steps = config.epochs * math.ceil(
        len(train_rows) / (config.batch_size * config.gradient_accumulation_steps)
    )
    if config.scheduler == "linear" or config.warmup_ratio:
        signature_config["epochs"] = config.epochs
    signature = hashlib.sha256(
        json.dumps(
            {
                "training_code_sha256": sha256(Path(__file__)),
                "slots_code": sha256(Path(__file__).with_name("slots.py"))
                if config.generator.use_fact_slots
                else None,
                "config": signature_config,
                "experiment": experiment,
                "data": data_fingerprint,
                "model_config": model.config.to_dict(),
                "vocab": tokenizer.get_vocab(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    epoch, next_batch, global_step, best_loss = 0, 0, 0, math.inf
    history: list[dict[str, Any]] = []
    train_loss_sum, train_token_count = 0.0, 0
    stale_epochs = 0
    if resume:
        if resume.parent.resolve() != output.resolve():
            raise ValueError("Copy the previous run directory to output before resuming")
        state = load_checkpoint(resume)
        if state.get("signature") != signature:
            raise ValueError("Resume config/model/tokenizer/data fingerprint differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, next_batch = state["epoch"], state["next_batch"]
        global_step, best_loss = state["global_step"], state["best_loss"]
        history = state["history"]
        stale_epochs = state["stale_epochs"]
        train_loss_sum, train_token_count = state["train_loss_sum"], state["train_token_count"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    run = {
        "experiment": experiment,
        "config": config.model_dump(mode="json"),
        "commit": commit,
        "data_fingerprint": data_fingerprint,
        "signature": signature,
        "device": device,
        "torch": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "checkpoint_selection": "validation_token_weighted_loss",
    }
    bundle_version = Path("TV3_SOURCE_VERSION.json")
    if bundle_version.is_file():
        run["code_bundle"] = json.loads(bundle_version.read_text("utf-8"))
    _write_json(output / "run.json", run)

    def checkpoint(target: str) -> None:
        save_checkpoint(
            output / target,
            {
                "version": 1,
                "signature": signature,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "next_batch": next_batch,
                "global_step": global_step,
                "best_loss": best_loss,
                "history": history,
                "stale_epochs": stale_epochs,
                "train_loss_sum": train_loss_sum,
                "train_token_count": train_token_count,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                "run": run,
            },
        )

    weights = slot_weights(config, model, tokenizer, device)
    patience = config.early_stopping_patience
    while epoch < config.epochs and (not patience or stale_epochs < patience):
        indices = list(range(len(train_rows)))
        random.Random(config.seed + epoch).shuffle(indices)
        batches = [
            indices[i : i + config.batch_size] for i in range(0, len(indices), config.batch_size)
        ]
        model.train()
        while next_batch < len(batches):
            group = batches[next_batch : next_batch + config.gradient_accumulation_steps]
            tokens = sum(len(train_rows[i]["labels"]) for batch in group for i in batch)
            optimizer.zero_grad(set_to_none=True)
            for batch_indices in group:
                batch = collate(
                    [train_rows[i] for i in batch_indices], tokenizer.pad_token_id, device
                )
                count = int((batch["labels"] != -100).sum())
                with autocast():
                    result = model(**batch)
                    loss = (
                        result.loss
                        if weights is None
                        else torch.nn.functional.cross_entropy(
                            result.logits.transpose(1, 2).float(),
                            batch["labels"],
                            weight=weights,
                            ignore_index=-100,
                            reduction="sum",
                        )
                        / count
                    )
                    del result
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "Non-finite training loss; use the last valid checkpoint"
                    )
                scaler.scale(loss * count / tokens).backward()
                train_loss_sum += float(loss.detach()) * count
                train_token_count += count
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            if config.precision != "fp16" and not torch.isfinite(norm):
                raise FloatingPointError("Non-finite gradient norm")
            old_scale = scaler.get_scale()
            for param_group in optimizer.param_groups:
                param_group["lr"] = step_lr(config, global_step, total_steps)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                global_step += 1
            next_batch += len(group)
            if scaler.get_scale() >= old_scale and global_step % config.save_every_steps == 0:
                checkpoint("last.pt")
            if stop_after_steps is not None and global_step >= stop_after_steps:
                checkpoint("last.pt")
                return {"status": "interrupted_smoke", "global_step": global_step}
        if global_step == 0:
            raise FloatingPointError(
                "No optimizer update succeeded; inspect FP16 overflow before continuing"
            )
        model.eval()
        validation_sum, validation_tokens = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(validation_rows), config.batch_size):
                batch = collate(
                    validation_rows[i : i + config.batch_size], tokenizer.pad_token_id, device
                )
                count = int((batch["labels"] != -100).sum())
                with autocast():
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite validation loss")
                validation_sum += float(loss) * count
                validation_tokens += count
        val_loss = validation_sum / validation_tokens
        history.append(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss_sum / train_token_count,
                "val_loss": val_loss,
            }
        )
        if config.preview_samples and config.generator.use_fact_slots:
            from .slots import preview

            with torch.inference_mode():
                history[-1]["validation_preview"] = preview(
                    model, tokenizer, validation_rows[: config.preview_samples], config.generator
                )
        print(json.dumps(history[-1]), flush=True)
        improved = val_loss < best_loss
        stale_epochs = 0 if improved else stale_epochs + 1
        best_loss = min(best_loss, val_loss)
        epoch, next_batch, train_loss_sum, train_token_count = epoch + 1, 0, 0.0, 0
        if improved:
            checkpoint("best.pt")
        checkpoint("last.pt")
        _write_json(output / "history.json", history)
    best = load_checkpoint(output / "best.pt")
    model.load_state_dict(best["model"])
    del best
    model.config.use_cache = True
    model.eval()
    model.save_pretrained(output / "best_model")
    tokenizer.save_pretrained(output / "best_model")
    _write_json(
        output / "best_model" / "tv3_generation_config.json",
        {
            **config.generator.model_dump(mode="json"),
            "model_name_or_path": ".",
            "local_files_only": True,
            "revision": None,
        },
    )
    hashes = {
        p.name: sha256(p)
        for p in sorted((output / "best_model").iterdir())
        if p.is_file() and p.name != "SHA256SUMS.json"
    }
    _write_json(output / "best_model" / "SHA256SUMS.json", hashes)
    return {
        "status": "complete",
        "stopped_early": epoch < config.epochs,
        "global_step": global_step,
        "best_val_loss": best_loss,
        "best_model": str(output / "best_model"),
        "history": history,
    }


def train_command(
    manifest: Path,
    config_path: Path,
    output: Path,
    experiment: str,
    *,
    precision: str | None = None,
    resume: str | None = None,
    development: bool = False,
    pilot: bool = False,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForSeq2SeqLM

    config = TrainConfig.model_validate_json(config_path.read_text("utf-8"))
    if not development and (
        config.seed != 42
        or not config.generator.revision
        or config.generator.num_beams != 4
        or (
            config.generator.no_repeat_ngram_size != 3
            and not (pilot and config.generator.use_fact_slots)
        )
    ):
        raise ValueError(
            "Official v2 requires a pinned revision, seed=42, num_beams=4 and no_repeat_ngram_size=3"
        )
    if precision:
        config = TrainConfig.model_validate({**config.model_dump(), "precision": precision})
    if config.warm_start_slots:
        folder = Path(config.generator.model_name_or_path)
        if not config.generator.local_files_only or not config.generator.use_fact_slots:
            raise ValueError("Warm start needs a local slots checkpoint")
        verify_export(folder)
        previous = GeneratorConfig.from_json(folder / "tv3_generation_config.json")
        if (
            not previous.use_fact_slots
            or previous.use_year_slots != config.generator.use_year_slots
        ):
            raise ValueError("Incompatible slot vocabulary")
    tokenizer = load_tokenizer(config.generator)
    report = audit_manifest(
        manifest,
        tokenizer,
        config.generator,
        experiments=(experiment,),
        development=development,
        pilot=pilot,
        include_test=False,
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "data_audit.json", report)
    if not report["ready"]:
        raise ValueError("Input data is not ready; see data_audit.json")
    train_rows = prepared_split(manifest, "train", experiment, tokenizer, config.generator)
    validation_rows = prepared_split(
        manifest, "validation", experiment, tokenizer, config.generator
    )
    fingerprint = hashlib.sha256(
        json.dumps([train_rows, validation_rows], sort_keys=True).encode()
    ).hexdigest()
    # Seed BEFORE initializing the model or any randomly initialized parameters.
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        config.generator.model_name_or_path,
        revision=config.generator.revision,
        local_files_only=config.generator.local_files_only,
    )
    if config.warm_start_slots:
        # Do not overwrite the financial embeddings learned by M3 V3.
        if model.get_input_embeddings().num_embeddings != len(tokenizer):
            raise ValueError("Checkpoint/tokenizer size mismatch")
    elif config.generator.use_fact_slots:
        from .slots import init_tokens

        init_tokens(model, tokenizer, config.generator.use_year_slots)
    checkpoint_path = None
    if resume:
        checkpoint_path = (
            output / ("best.pt" if resume == "best" else "last.pt")
            if resume in {"last", "best"}
            else Path(resume)
        )
    result = train_loop(
        model,
        tokenizer,
        train_rows,
        validation_rows,
        config,
        output,
        experiment=experiment,
        data_fingerprint=fingerprint,
        resume=checkpoint_path,
    )
    result["mode"] = report["mode"]
    _write_json(output / "result.json", result)
    return result

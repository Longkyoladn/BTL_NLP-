"""Train the TV2 extractor and validate with sentence-level masked BCE."""

import json
import math
import random
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .bartpho import BartphoCounter
from .checkpoint import (
    CHECKPOINT_VERSION,
    resume_checkpoint,
    rng_state,
    save_checkpoint,
)
from .dataset import SentenceBatch, SentenceWindow, collate_windows, owning_windows
from .infer import salience_scores, score_windows
from .model import BiLSTMAttention
from .records import JsonObject
from .selection import count_whitespace_tokens, select_sentences
from .training_data import TrainingData, load_training_data


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 0.001
    batch_size: int = 4
    epochs: int = 10
    seed: int = 42
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    device: str = "cpu"
    precision: str = "off"
    embedding_dim: int = 128
    hidden_size: int = 64
    dropout: float = 0.2
    window_size: int = 128
    overlap: int = 32
    max_tokens: int = 128
    selection_metric: str = "validation_bce"
    selection_top_k: int = 5
    selection_token_budget: int = 120
    use_structural_features: bool = False
    selection_tokenizer: str | None = None
    pos_weight_mode: str = "balanced"
    selection_section_bonus: float = 0.0
    focal_gamma: float = 0.0

    def __post_init__(self) -> None:
        if type(self.use_structural_features) is not bool:
            raise ValueError("use_structural_features must be a boolean")
        if self.pos_weight_mode not in ("balanced", "sqrt"):
            raise ValueError("pos_weight_mode must be balanced or sqrt")
        if (
            isinstance(self.selection_section_bonus, bool)
            or not isinstance(self.selection_section_bonus, (int, float))
            or not math.isfinite(self.selection_section_bonus)
            or self.selection_section_bonus < 0
        ):
            raise ValueError("selection_section_bonus must be a non-negative finite number")
        if (
            isinstance(self.focal_gamma, bool)
            or not isinstance(self.focal_gamma, (int, float))
            or not math.isfinite(self.focal_gamma)
            or self.focal_gamma < 0
        ):
            raise ValueError("focal_gamma must be a non-negative finite number")
        for name in (
            "batch_size",
            "epochs",
            "accumulation_steps",
            "embedding_dim",
            "hidden_size",
            "window_size",
            "max_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.selection_metric not in ("validation_bce", "recall_at_token_budget"):
            raise ValueError("selection_metric must be validation_bce or recall_at_token_budget")
        for value in (self.selection_token_budget, self.selection_top_k):
            if type(value) is not int or value < 0:
                raise ValueError("Selection budget and top_k must be non-negative integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a non-negative 32-bit integer")
        if type(self.overlap) is not int or not 0 <= self.overlap < self.window_size:
            raise ValueError("Require 0 <= overlap < window_size")
        if not all(
            math.isfinite(value) and value > 0 for value in (self.learning_rate, self.gradient_clip)
        ):
            raise ValueError("learning_rate and gradient_clip must be positive and finite")
        if not 0 <= self.dropout < 1:
            raise ValueError("Require 0 <= dropout < 1")
        if self.device not in ("cpu", "cuda") or self.precision not in ("off", "fp16", "bf16"):
            raise ValueError("Use cpu/cuda and off/fp16/bf16 for device and precision")
        if self.device == "cpu" and self.precision != "off":
            raise ValueError("Mixed precision is supported on CUDA")


Owners = dict[tuple[str, str], int]
ResumeSource = Literal["last", "best"]


def loss_mask(batch: SentenceBatch, owners: Owners) -> Tensor:
    mask = batch.label_mask & batch.sentence_mask
    for row, window in enumerate(batch.windows):
        for col, sentence in enumerate(window.sentences):
            if owners.get((window.document_id, sentence["sentence_id"])) != window.start:
                mask[row, col] = False
    return mask


def train_label_counts(windows: Iterable[SentenceWindow], owners: Owners) -> tuple[int, int]:
    """Count reviewed/synthetic positive and negative training labels once each."""
    positives = negatives = 0
    for window in windows:
        for sentence, ids, label in zip(
            window.sentences, window.token_ids, window.labels, strict=True
        ):
            if ids and owners[(window.document_id, sentence["sentence_id"])] == window.start:
                positives += label == 1
                negatives += label == 0
    return positives, negatives


def masked_bce(
    logits: Tensor,
    labels: Tensor,
    mask: Tensor,
    criterion: nn.BCEWithLogitsLoss,
    *,
    focal_gamma: float = 0.0,
) -> Tensor:
    """Summed BCE or Focal-BCE loss, normalized downstream by valid owning sentence count."""
    x = logits[mask].float()
    y = labels[mask].float()
    if focal_gamma == 0.0:
        return criterion(x, y)
    if x.numel() == 0:
        return x.sum()
    bce = nn.functional.binary_cross_entropy_with_logits(
        x, y, pos_weight=criterion.pos_weight, reduction="none"
    )
    signed_logits = x * (1.0 - 2.0 * y)
    if focal_gamma < 1.0:
        # A fractional power has a singular derivative when sigmoid underflows to zero.
        modulating = torch.exp(focal_gamma * nn.functional.logsigmoid(signed_logits))
    else:
        modulating = torch.sigmoid(signed_logits).pow(focal_gamma)
    return (modulating * bce).sum()


@dataclass
class EpochResult:
    loss: float | None
    batches: int
    skipped_batches: int
    steps: int
    gradient_norm: float | None
    labeled_sentences: int
    overflow_steps: int


def run_epoch(
    model: BiLSTMAttention,
    batches: Iterable[SentenceBatch],
    owners: Owners,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
    config: TrainConfig,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochResult:
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    count = batch_count = skipped = steps = 0
    pending_batches = pending_labels = overflow_steps = 0
    max_gradient: float | None = None
    amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[config.precision]

    def step() -> None:
        nonlocal pending_batches, pending_labels, steps, max_gradient, overflow_steps
        assert optimizer is not None
        scaler.unscale_(optimizer)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(pending_labels)
        norm = float(nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip))
        if math.isfinite(norm):
            scaler.step(optimizer)
            steps += 1
            max_gradient = norm if max_gradient is None else max(max_gradient, norm)
        elif not scaler.is_enabled():
            raise FloatingPointError("Non-finite gradient norm")
        else:
            overflow_steps += 1
        # In FP16, GradScaler has already recorded any overflow during unscale_.
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        pending_batches = pending_labels = 0

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for batch in batches:
            batch_count += 1
            mask = loss_mask(batch, owners)
            labels_in_batch = int(mask.sum())
            if not labels_in_batch:
                skipped += 1
                continue
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, _ = model(*batch.model_inputs(device))
            loss = masked_bce(
                logits,
                batch.labels.to(device),
                mask.to(device),
                criterion,
                focal_gamma=config.focal_gamma,
            )
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite masked BCE")
            loss_total += value
            count += labels_in_batch
            if training:
                scaler.scale(loss).backward()
                pending_batches += 1
                pending_labels += labels_in_batch
                if pending_batches == config.accumulation_steps:
                    step()
    if pending_batches:
        step()
    return EpochResult(
        loss_total / count if count else None,
        batch_count,
        skipped,
        steps,
        max_gradient,
        count,
        overflow_steps,
    )


def validation_recall(
    model: BiLSTMAttention,
    windows: list[SentenceWindow],
    owners: Owners,
    device: torch.device,
    config: TrainConfig,
    counter: BartphoCounter | None = None,
) -> float | None:
    sentences: dict[str, list[JsonObject]] = {}
    positives: dict[str, set[str]] = {}
    for window in windows:
        for sentence, label in zip(window.sentences, window.labels, strict=True):
            identifier = sentence["sentence_id"]
            doc = window.document_id
            if owners.get((doc, identifier)) != window.start:
                continue
            sentences.setdefault(doc, []).append(sentence)
            if label == 1:
                positives.setdefault(doc, set()).add(identifier)
    count = sum(map(len, positives.values()))
    if not count:
        return None
    logits = score_windows(model, windows, device, config.batch_size)
    hits = 0
    for doc, expected in positives.items():
        selected, _ = select_sentences(
            sentences[doc],
            salience_scores(logits[doc]),
            top_k=config.selection_top_k,
            token_budget=config.selection_token_budget,
            count_tokens=counter or count_whitespace_tokens,
            section_bonus=config.selection_section_bonus,
        )
        hits += len(expected & {sentence["sentence_id"] for sentence in selected})
    return hits / count


def run_training(
    data: TrainingData, config: TrainConfig, output: Path, *, resume: ResumeSource | None = None
) -> Iterator[JsonObject]:
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16")
    random.seed(config.seed)
    torch.manual_seed(config.seed)

    train_owners = owning_windows(data.train)
    val_owners = owning_windows(data.validation)
    positives, negatives = train_label_counts(data.train, train_owners)
    if not positives + negatives:
        raise ValueError("Training has no valid labeled sentences")
    raw_ratio = negatives / positives if positives and negatives else 1.0
    pos_weight = math.sqrt(raw_ratio) if config.pos_weight_mode == "sqrt" else raw_ratio
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device), reduction="sum"
    )
    model = BiLSTMAttention(
        len(data.vocabulary),
        config.embedding_dim,
        config.hidden_size,
        config.dropout,
        use_structural_features=config.use_structural_features,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")

    options = asdict(config)
    last, best = output / "last.ckpt", output / "best.ckpt"
    completed = global_step = 0
    best_loss: float | None = None
    best_recall: float | None = None
    if resume:
        completed, global_step, best_loss, best_recall = resume_checkpoint(
            last if resume == "last" else best,
            model,
            optimizer,
            scaler,
            config=options,
            vocabulary=data.vocabulary.tokens,
            fingerprint=data.fingerprint,
            device=device,
        )
    elif last.exists() or best.exists():
        raise ValueError("Output already has checkpoints; use --resume or another directory")

    counter = (
        BartphoCounter.load(config.selection_tokenizer) if config.selection_tokenizer else None
    )
    collate = partial(collate_windows, use_structural_features=config.use_structural_features)
    for epoch in range(completed + 1, config.epochs + 1):
        train_loader = DataLoader(
            data.train,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(config.seed + epoch),
        )
        validation_loader = DataLoader(
            data.validation,
            batch_size=config.batch_size,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(config.seed),
        )
        train = run_epoch(
            model, train_loader, train_owners, criterion, device, config, scaler, optimizer
        )
        validation = run_epoch(
            model, validation_loader, val_owners, criterion, device, config, scaler
        )
        global_step += train.steps
        recall = None
        improved = validation.loss is not None and (
            best_loss is None or validation.loss < best_loss
        )
        if config.selection_metric == "recall_at_token_budget":
            recall = validation_recall(
                model, list(data.validation), val_owners, device, config, counter
            )
            improved = recall is not None and (
                best_recall is None or recall > best_recall or (recall == best_recall and improved)
            )
        if improved:
            best_loss, best_recall = validation.loss, recall
        state = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "architecture": "bilstm_attention_v1",
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": rng_state(device),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "epoch": epoch,
            "global_step": global_step,
            "config": options,
            "best_validation_loss": best_loss,
            "best_validation_recall": best_recall,
            "vocabulary": list(data.vocabulary.tokens),
            "data_fingerprint": data.fingerprint,
            "device_type": device.type,
            "torch_version": str(torch.__version__),
        }
        if improved:
            save_checkpoint(best, state)
        save_checkpoint(last, state)
        yield {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train.loss,
            "validation_loss": validation.loss,
            "validation_recall_at_token_budget": recall,
            "selection_metric": config.selection_metric,
            "best_validation_loss": best_loss,
            "best_validation_recall": best_recall,
            "train_batches": train.batches,
            "validation_batches": validation.batches,
            "skipped_train_batches": train.skipped_batches,
            "skipped_validation_batches": validation.skipped_batches,
            "train_labeled_sentences": train.labeled_sentences,
            "validation_labeled_sentences": validation.labeled_sentences,
            "overflow_steps": train.overflow_steps,
            "max_gradient_norm_before_clipping": train.gradient_norm,
            "positive_labels": positives,
            "negative_labels": negatives,
            "pos_weight": pos_weight,
        }


def train_command(
    config_path: Path,
    manifest: Path | None,
    output: Path,
    epochs: int | None,
    resume: ResumeSource | None,
    tokenizer: str | None = None,
) -> None:
    options = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(options, dict):
        raise ValueError("Training config must be a JSON object")
    if tokenizer:
        options["selection_tokenizer"] = tokenizer
    if options.get("selection_tokenizer"):
        options.setdefault("selection_token_budget", 1024)
        options.setdefault("selection_metric", "recall_at_token_budget")
    config = TrainConfig(**options)
    if epochs is not None:
        config = replace(config, epochs=epochs)
    data = load_training_data(
        manifest,
        window_size=config.window_size,
        overlap=config.overlap,
        max_tokens=config.max_tokens,
    )
    for row in run_training(data, config, output, resume=resume):
        print(json.dumps(row, allow_nan=False), flush=True)

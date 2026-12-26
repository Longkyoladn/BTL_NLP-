"""Score original sentences once with a verified extractor checkpoint."""

import math
from collections.abc import Sequence
from pathlib import Path

import torch

from .bartpho import BartphoCounter
from .checkpoint import load_checkpoint
from .dataset import ExtractorDataset, SentenceWindow, collate_windows, owning_windows
from .evidence import FactPolicy, extract_ranked
from .model import BiLSTMAttention
from .records import JsonObject
from .tokenizer import Vocabulary


def score_windows(
    model: BiLSTMAttention,
    windows: Sequence[SentenceWindow],
    device: torch.device,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    """Return logits indexed by document and sentence, from the owning window only."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    owners = owning_windows(windows)
    scores: dict[str, dict[str, float]] = {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = collate_windows(
                windows[start : start + batch_size],
                use_structural_features=getattr(model, "use_structural_features", False),
            )
            logits, _ = model(*batch.model_inputs(device))
            if logits.shape != batch.sentence_mask.shape:
                raise ValueError("Model logits must match the batch sentence mask")
            for window, values in zip(batch.windows, logits.cpu().tolist(), strict=True):
                document_scores = scores.setdefault(window.document_id, {})
                for sentence, value in zip(window.sentences, values):
                    sentence_id = sentence["sentence_id"]
                    if owners.get((window.document_id, sentence_id)) == window.start:
                        if not math.isfinite(value):
                            raise ValueError(
                                f"Non-finite logit for {window.document_id}/{sentence_id}"
                            )
                        document_scores[sentence_id] = value
    return scores


def salience_scores(logits: dict[str, float]) -> dict[str, float]:
    # The sign branch avoids overflow for large negative logits.
    return {
        key: 1 / (1 + math.exp(-value)) if value >= 0 else math.exp(value) / (1 + math.exp(value))
        for key, value in logits.items()
    }


class ExtractorInference:
    def __init__(self, checkpoint: Path, device: str = "cpu") -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError("Inference device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        self.device = torch.device(device)
        # Inference can restore CUDA-trained weights on CPU. It does not restore optimizer or RNG.
        state = load_checkpoint(checkpoint)
        config = state.get("config")
        tokens = state.get("vocabulary")
        if (
            not isinstance(config, dict)
            or not isinstance(tokens, list)
            or not isinstance(state.get("model"), dict)
            or state.get("architecture", "bilstm_attention_v1") != "bilstm_attention_v1"
        ):
            raise ValueError("Invalid BiLSTM-Attention checkpoint metadata")
        for field in ("embedding_dim", "hidden_size", "window_size", "max_tokens"):
            if type(config.get(field)) is not int or config[field] < 1:
                raise ValueError(f"Invalid checkpoint {field}")
        if (
            type(config.get("overlap")) is not int
            or not 0 <= config["overlap"] < config["window_size"]
        ):
            raise ValueError("Invalid checkpoint overlap")
        self.config = config
        self.epoch = state.get("epoch")
        self.vocabulary = Vocabulary(tokens)
        # Dropout is disabled by eval. Constructing the model need not perturb the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            self.model = BiLSTMAttention(
                len(tokens),
                config["embedding_dim"],
                config["hidden_size"],
                use_structural_features=config.get("use_structural_features", False),
            )
        try:
            self.model.load_state_dict(state["model"], strict=True)
        except RuntimeError as error:
            raise ValueError("Incompatible BiLSTM-Attention checkpoint weights") from error
        self.model.to(self.device).eval()

    def logits(self, document: JsonObject, batch_size: int = 4) -> dict[str, float]:
        windows = ExtractorDataset(
            [document],
            self.vocabulary,
            synthetic=(document.get("metadata") or {}).get("synthetic") is True,
            window_size=self.config["window_size"],
            overlap=self.config["overlap"],
            max_tokens=self.config["max_tokens"],
        )
        return score_windows(self.model, list(windows), self.device, batch_size).get(
            document["document_id"], {}
        )

    def extract(
        self,
        document: JsonObject,
        *,
        top_k: int,
        token_budget: int,
        batch_size: int = 4,
        counter: BartphoCounter | None = None,
        section_bonus: float | None = None,
        fact_policy: FactPolicy = "raw",
        render_budget_aware: bool = False,
        cost_alpha: float = 0.0,
        role_bonus: float = 0.0,
        verifier_feedback: list[JsonObject] | None = None,
    ) -> JsonObject:
        bonus = (
            float(self.config.get("selection_section_bonus", 0.0))
            if section_bonus is None
            else section_bonus
        )
        return extract_ranked(
            document,
            salience_scores(self.logits(document, batch_size)),
            method="bilstm",
            top_k=top_k,
            token_budget=token_budget,
            counter=counter,
            section_bonus=bonus,
            fact_policy=fact_policy,
            render_budget_aware=render_budget_aware,
            cost_alpha=cost_alpha,
            role_bonus=role_bonus,
            verifier_feedback=verifier_feedback,
        )

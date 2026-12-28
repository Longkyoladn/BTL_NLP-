"""Lazy BARTpho inference and the callable expected by TV5's pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from schemas.contracts import EvidenceBundleV1Contract

from .config import GeneratorConfig
from .formatting import parse_summary
from .inputs import render_evidence


class GenerationError(RuntimeError):
    """Keep model output and configuration available when a generation fails."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"status": "ERROR", "stage": "generator", "error": str(self), **self.details}


def load_tokenizer(config: GeneratorConfig) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise GenerationError('Install TV3 dependencies: pip install -e ".[tv3]"') from exc
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        revision=config.revision,
        local_files_only=config.local_files_only,
    )
    if config.use_fact_slots:
        from .slots import register

        register(tokenizer, config.use_year_slots)
    return tokenizer


class BartphoGenerator:
    """Pretrained baseline or a local fine-tuned checkpoint; never silently use the mock."""

    def __init__(
        self,
        config: GeneratorConfig | None = None,
        *,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self.config = config or GeneratorConfig()
        self.tokenizer = tokenizer
        self.model = model
        self.last_run: dict[str, Any] = {}

    @property
    def model_version(self) -> str:
        revision = self.config.revision or "default"
        return f"generator:bartpho:{self.config.model_name_or_path}@{revision}"

    def _load(self) -> Any:
        try:
            import torch
        except ImportError as exc:
            raise GenerationError('Install TV3 dependencies: pip install -e ".[tv3]"') from exc
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(self.config)
        if self.model is None:
            directory = Path(self.config.model_name_or_path)
            if (directory / "SHA256SUMS.json").is_file():
                from .train import verify_export

                verify_export(directory)
            try:
                from transformers import AutoModelForSeq2SeqLM
            except ImportError as exc:
                raise GenerationError('Install TV3 dependencies: pip install -e ".[tv3]"') from exc
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model_name_or_path,
                revision=self.config.revision,
                local_files_only=self.config.local_files_only,
            )
        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise GenerationError("CUDA was requested but is unavailable")
        self.model.to(device)
        self.model.eval()
        return torch

    def __call__(
        self,
        evidence_bundle: dict[str, Any],
        verifier_feedback: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.last_run = {
            "document_id": evidence_bundle.get("document_id"),
            "model_version": self.model_version,
            "config": self.config.model_dump(mode="json"),
        }
        try:
            validated = EvidenceBundleV1Contract.model_validate(evidence_bundle)
            if validated.status != "OK" or not any(s.text.strip() for s in validated.sentences):
                raise ValueError("NO_EVIDENCE: generator requires non-empty evidence")
            if self.tokenizer is None:
                self.tokenizer = load_tokenizer(self.config)
            rendered = render_evidence(
                evidence_bundle, self.tokenizer, self.config, verifier_feedback
            )
            self.last_run["input"] = rendered.to_dict()
            torch = self._load()
            position_limit = getattr(self.model.config, "max_position_embeddings", 1024)
            if self.config.max_input_tokens > position_limit:
                raise ValueError(f"max_input_tokens exceeds model position limit {position_limit}")
            encoded = self.tokenizer(
                rendered.source_text, return_tensors="pt", truncation=False, add_special_tokens=True
            )
            encoded = {
                key: value.to(self.model.device)
                for key, value in encoded.items()
                if key in {"input_ids", "attention_mask"}
            }
            # Tokenizers may expose a slightly different __call__ implementation: fail closed.
            if encoded["input_ids"].shape[-1] > self.config.max_input_tokens:
                raise ValueError("Encoded evidence exceeds max_input_tokens")
            kwargs: dict[str, Any] = dict(self.config.generation_kwargs())
            if self.config.use_fact_slots:
                from .slots import ground, mapping, restore, unavailable

                slots = mapping(evidence_bundle, rendered.fact_ids, self.config.use_year_slots)
                kwargs["suppress_tokens"] = unavailable(self.tokenizer, slots)
            with torch.inference_mode():
                tokens = self.model.generate(**encoded, **kwargs)
            text = self.tokenizer.decode(tokens[0], skip_special_tokens=True)
            self.last_run["raw_text"] = text
            draft = parse_summary(
                restore(ground(text, slots, hybrid_v4=self.config.hybrid_v4), slots)
                if self.config.use_fact_slots
                else text
            )
            draft["generation_metadata"] = dict(self.last_run)
            return draft
        except GenerationError as exc:
            raise GenerationError(str(exc), details={**self.last_run, **exc.details}) from exc
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            raise GenerationError(str(exc), details=dict(self.last_run)) from exc

    def audit_config(self) -> dict[str, Any]:
        """JSON-safe settings used by TV5's reproducible run ID."""
        return self.config.model_dump(mode="json")

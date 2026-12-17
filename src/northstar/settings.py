"""One explicit configuration shared by training and both answer paths."""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    """Shared model, retrieval, and training configuration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    base_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    base_revision: str = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts/local-hybrid")
    # Operational switch, not a model setting: do not invalidate saved scores.
    serve_only: bool = Field(default=False, exclude=True)
    top_k: int = Field(default=3, gt=0, le=20, strict=True)
    min_score: float = Field(default=0.40, ge=0, le=1)
    chunk_tokens: int = Field(default=256, gt=16, le=256, strict=True)
    max_sequence_length: int = Field(default=768, gt=0, le=2048, strict=True)
    max_new_tokens: int = Field(default=80, gt=0, le=512, strict=True)
    epochs: int = Field(default=8, gt=0, le=100, strict=True)
    learning_rate: float = Field(default=0.0002, gt=0, le=0.1)
    seed: int = 42
    rank: int = Field(default=8, gt=0, le=128, strict=True)
    alpha: int = Field(default=16, gt=0, strict=True)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj"], min_length=1
    )

    @property
    def adapter_dir(self) -> Path:
        """Return the adapter path inside the configured artifact directory."""
        return self.artifact_dir / "adapter"


def load_settings() -> Settings:
    """Process variables override .env; only read Northstar settings."""
    values = {**dotenv_values(".env"), **os.environ}
    overrides = {}
    for field in (
        "artifact_dir",
        "serve_only",
        "top_k",
        "min_score",
        "epochs",
        "learning_rate",
        "seed",
    ):
        value = values.get(f"NORTHSTAR_{field.upper()}")
        if value is not None:
            overrides[field] = (
                int(value) if field in {"top_k", "epochs", "seed"} else value
            )
    return Settings(**overrides)

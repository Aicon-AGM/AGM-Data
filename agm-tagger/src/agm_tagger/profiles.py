"""Load model-role configuration independently of GPU or provider availability."""
import os
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColdStart(Section):
    mode: Literal["cold_start_single"]
    profile: str = Field(min_length=1, pattern=r"\S")
    model_id: str = Field(min_length=1)
    inference_protocol: Literal["/v1/chat/completions"]
    routine_thinking: StrictBool
    zoom_review_thinking: StrictBool


class Distillation(Section):
    profile: Literal["tagger_8b_distilled"]
    student_base: str = Field(min_length=1)
    checkpoint: str | None


class Consensus(Section):
    teachers: list[str]


class Generation(Section):
    proposed_base: str = Field(min_length=1)
    enabled: Literal[False]


class ModelRoles(Section):
    cold_start: ColdStart
    distillation: Distillation
    final_consensus: Consensus
    generation: Generation | None = None  # Accept older configuration files.

    @classmethod
    def load_config(cls, path: Path | None = None):
        if path is None:
            override = os.getenv("AGM_MODEL_CONFIG")
            path = Path(override) if override else Path(__file__).resolve().parents[2] / "configs/models.yaml"
            if not override and not path.exists():
                path = Path(sys.prefix, "share", "agm-tagger", "models.yaml")
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

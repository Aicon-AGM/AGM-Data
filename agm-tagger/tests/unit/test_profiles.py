from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agm_tagger.profiles import ModelRoles


def test_project_model_roles_are_independent():
    roles = ModelRoles.load_config()
    assert roles.cold_start.model_id == roles.distillation.student_base == "Qwen/Qwen3.5-9B"
    assert roles.distillation.checkpoint is None
    assert roles.generation is None


def test_invalid_config_fails_at_startup(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "configs/models.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["generation"] = {"enabled": True, "proposed_base": "legacy"}
    path = tmp_path / "profiles.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setenv("AGM_MODEL_CONFIG", str(path))
    with pytest.raises(ValidationError):
        ModelRoles.load_config()

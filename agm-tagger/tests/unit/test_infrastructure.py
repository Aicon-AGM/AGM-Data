import importlib.util
import json
import os
import re
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml


PROJECT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT / "infra" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_private_environment_is_exclusive_and_random(tmp_path):
    init_env = module("init_env")
    (tmp_path / ".env.example").write_bytes((PROJECT / ".env.example").read_bytes())
    result = init_env.initialize(tmp_path)
    data = result.read_text(encoding="utf-8")
    keys = dict(line.split("=", 1) for line in data.splitlines() if "=" in line and not line.startswith("#"))
    secrets = [val for key, val in keys.items() if key.endswith(("PASSWORD", "_KEY", "_SALT"))]
    assert len(secrets) == len(set(secrets)) == 8
    assert all(re.fullmatch("[0-9a-f]{64}", val) for val in secrets)
    if os.name == "posix":
        assert result.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        init_env.initialize(tmp_path)
    assert result.read_text(encoding="utf-8") == data


def test_compose_exposure_dependencies_and_policies():
    stack = yaml.safe_load((PROJECT / "compose.yaml").read_text(encoding="utf-8"))
    services = stack["services"]
    assert stack["networks"]["backend"]["internal"]
    assert {svc for svc, settings in services.items() if settings.get("ports")} == {"api", "minio", "imgproxy"}
    for settings in services.values():
        assert all(port.startswith("127.0.0.1:") for port in settings.get("ports", []))
        if "image" in settings:
            assert re.search(r"@sha256:[a-f0-9]{64}$", settings["image"])
    api = services["api"]
    assert any(isinstance(vol, dict) and vol["read_only"] and vol["target"] == "/data/import" for vol in api["volumes"])
    assert api["depends_on"]["minio-init"]["condition"] == "service_completed_successfully"
    assert api["environment"]["AWS_ACCESS_KEY_ID"] != services["minio"]["environment"]["MINIO_ROOT_USER"]
    assert services["imgproxy"]["environment"]["AWS_ACCESS_KEY_ID"] != api["environment"]["AWS_ACCESS_KEY_ID"]
    reader = json.loads((PROJECT / "infra/read-assets.json").read_text(encoding="utf-8"))
    assert {action for stmt in reader["Statement"] for action in stmt["Action"]} == {"s3:GetObject", "s3:GetBucketLocation"}


def test_collection_definitions_and_incompatible_existing_schema(monkeypatch):
    qdrant = module("qdrant_init")
    with pytest.raises(ValueError):
        qdrant.layouts(512)
    expected = qdrant.layouts(768)
    assert sorted(expected) == ["agm_face", "agm_scene", "agm_struct", "agm_style"]
    assert expected["agm_scene"][0]["sscd"]["size"] == 512
    assert expected["agm_struct"][0] == {"distance": "Euclid", "size": 1024}
    assert qdrant.vector_signature({"scene": {"size": 768, "distance": "Cosine", "on_disk": False}}) == {"scene": expected["agm_scene"][0]["scene"]}
    state = {}
    changes = []

    def handler(url, key, method="GET", body=None):
        name = url.split("collections/")[1].split("/")[0]
        if method == "GET":
            if name not in state:
                raise HTTPError(url, 404, "unavailable", None, None)
            return {"result": state[name]}
        changes.append((name, body))
        if "vectors" in body:
            state[name] = {"config": {"params": {"vectors": body["vectors"]}}, "payload_schema": {}}
        else:
            state[name]["payload_schema"][body["field_name"]] = {"data_type": body["field_schema"]}
        return {"result": True}

    monkeypatch.setattr(qdrant, "call", handler)
    qdrant.ensure_collections("http://unit", "key", 768)
    first_writes = len(changes)
    assert first_writes == len(expected) + sum(len(fields) for _, fields in expected.values())
    qdrant.ensure_collections("http://unit", "key", 768)
    assert len(changes) == first_writes
    with pytest.raises(ValueError, match="explicit migration"):
        qdrant.ensure_collections("http://unit", "key", 1024)
    state["agm_style"]["payload_schema"]["asset_id"]["data_type"] = "integer"
    with pytest.raises(ValueError, match="index type"):
        qdrant.ensure_collections("http://unit", "key", 768)

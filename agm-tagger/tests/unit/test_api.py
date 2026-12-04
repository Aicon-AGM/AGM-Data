import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from agm_tagger import http_models as wire
from agm_tagger.main import create_app
from agm_tagger.storage import AssetStore, S3Objects, ServiceError, StorageConfig


ASSET = "sha256:" + "a" * 64
ID_LIST = ["sha256:" + x * 64 for x in "abc"]


@pytest.fixture
def config(tmp_path):
    imports = tmp_path / "imports"
    imports.mkdir()
    return StorageConfig(imports, tmp_path / "state")


@pytest.fixture
def client(config):
    with TestClient(create_app(config)) as http:
        yield http


def source(name):
    return {"source_uri": str(name), "shoot_id": "shoot-01", "source_type": "real_editorial_shoot"}


def photo(path, size=(800, 768)):
    Image.new("RGB", size, color=(230, 160, 109)).save(path)
    return path


def send(client, items):
    return client.post("/v2/assets/ingest", json={"items": items})


def test_ingest_bytes_lineage_and_restart(config):
    path = photo(config.import_root / "写真一.png")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    asset = "sha256:" + digest
    with TestClient(create_app(config)) as client:
        assert client.get("/healthz").json()["storage"] == "local"
        resp = send(client, [source(path.name), source(path.as_uri())])
        assert resp.status_code == 202
        batch = resp.json()
        assert batch["accepted"] == [{"asset_id": asset, "status": "INGESTED"}]
        assert batch["duplicates"] == [asset]
        assert not batch["rejected"]
        second = source(path)
        second["shoot_id"] = "conflicting-reimport"
        assert send(client, [second]).json()["duplicates"] == [asset]
        assert client.get("/v2/assets/" + asset).status_code == 503
    assert path.read_bytes() == data
    raw = config.data_root / "raw" / digest[:2] / digest[2:4] / (digest + ".png")
    assert raw.read_bytes() == data
    assert len(list(config.data_root.rglob("*.webp"))) == 1
    with TestClient(create_app(config)) as reopened:
        resp = reopened.get("/v2/assets/" + asset, params={"include_signed_urls": False})
        assert resp.status_code == 200
        payload = resp.json()
        record = payload["record"]
        assert record["schema_version"] == "agm.asset.v2.0"
        assert record["layer1_optical_physics"] is None
        assert record["data_hygiene"]["split_lock"] is None
        assert record["lineage"]["shoot_id"] == "shoot-01"
        assert record["media_meta"]["width"] == 800
        assert record["media_meta"]["uri_original"] == raw.as_uri()
        assert not any(payload["media_urls"].values())


def test_limits_and_confinement(client, config):
    root = config.import_root
    photo(root / "small.jpg", (800, 767))
    (root / "corrupt.jpg").write_bytes(b"not an image")
    photo(root.parent / "outside.png")
    good = photo(root / "good.jpg")
    (root / "trunc.jpg").write_bytes(good.read_bytes()[:-800])
    uris = ["small.jpg", "missing.png", "../outside.png", "https://example.org/image.jpg",
            "corrupt.jpg", "trunc.jpg", str(root), "file://remote/pic.png", "///server/pic"]
    resp = send(client, [source(u) for u in uris + ["good.jpg"]])
    assert resp.status_code == 202
    batch = resp.json()
    assert [r["uri"] for r in batch["rejected"]] == uris
    assert {r["error_code"] for r in batch["rejected"]} == {"ERR_INVALID_IMAGE"}
    assert len(batch["accepted"]) == 1
    assert not list(config.data_root.glob(".tmp*"))


def test_overlapping_directories_rejected(config):
    with pytest.raises(ValueError, match="disjoint"):
        AssetStore(StorageConfig(config.import_root, config.import_root / "state"))


def test_race_is_one_original(config, client):
    name = photo(config.import_root / "in.png").name
    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(lambda _: send(client, [source(name)]).json(), range(12)))
    assert sum(len(b["accepted"]) for b in batches) == 1
    assert sum(len(b["duplicates"]) for b in batches) == 11
    assert len(list((config.data_root / "raw").rglob("*.png"))) == 1


def look():
    return {"look_name": "逆光", "asset_ids": ID_LIST,
            "invariant_anchors": [{"dim": "rim", "desc": "轮廓边缘略亮", "evidence_regions": [
                {"asset_id": x, "bbox_norm": [0.1, 0.2, 0.8, 0.9]} for x in ID_LIST[:2]]}],
            "non_invariant_distractors": []}


def curated(ok=True):
    return {"pair_id": ASSET, "decision": "ACCEPT", "checks": {
        "gender_age_preserved": True, "skin_tone_no_drift": True, "pose_and_hand_intact": ok,
        "layout_not_collapsed": True, "target_style_achieved": True, "no_source_lighting_leak": True}}


def verdict(payload, mode="curated_pair"):
    return {"task_id": "review-1", "reviewer_id": "reviewer-1", "idempotency_key": "key-1",
            "elapsed_ms": 1200, "mode": mode, "verdict": payload}


def test_api_interfaces_do_not_report_unavailable_work_as_finished(client):
    requests = [
        ("post", "/v2/tagger/run-l1-l2", {"json": {"asset_ids": [ASSET]}}),
        ("get", "/v2/workbench/next-task", {"params": {"reviewer_id": "r"}}),
        ("post", "/v2/workbench/submit-verdict", {"json": verdict(curated())}),
        ("post", "/v2/looks/compile-spec-card", {"json": look()}),
        ("get", "/v2/workbench/qa-metrics", {}),
        ("post", "/v2/datasets/compile-snapshot", {"json": {"snapshot_name": "s", "filter_sql_or_predicates": {},
                                                            "output_format": "parquet"}}),
        ("get", "/v2/jobs/unallocated", {}),
    ]
    for method, url, kwargs in requests:
        resp = client.request(method, url, **kwargs)
        assert resp.status_code == 503, resp.text
        body = resp.json()
        assert set(body) == {"error_code", "message", "request_id", "details"}
        assert body["error_code"] == "ERR_SERVICE_UNAVAILABLE"
        assert resp.headers["x-request-id"] == body["request_id"]
    with client.websocket_connect("/v2/ws/workbench?reviewer_id=r") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
        assert exc.value.code == 1013


def test_http_validation_envelopes(client):
    assert client.get("/v2/assets/" + ASSET).json()["error_code"] == "ERR_NOT_FOUND"
    assert client.get("/absent").json()["error_code"] == "ERR_NOT_FOUND"
    assert client.get("/v2/assets/ingest").json()["error_code"] == "ERR_SCHEMA_VALIDATION"
    assert client.post("/v2/assets/" + ASSET).json()["error_code"] == "ERR_HTTP"
    assert send(client, []).json()["error_code"] == "ERR_SCHEMA_VALIDATION"
    short = look()
    short["asset_ids"] = ID_LIST[:2]
    assert client.post("/v2/looks/compile-spec-card", json=short).json()["error_code"] == "ERR_INSUFFICIENT_LOOK_REFS"
    assert client.post("/v2/workbench/submit-verdict", json=verdict(curated(False))).status_code == 422
    assert client.post("/v2/workbench/submit-verdict", json=verdict(curated(), "arena")).status_code == 422
    assert client.post("/v2/tagger/run-l1-l2", json={"asset_ids": [ASSET, ASSET]}).status_code == 422
    assert client.post("/v2/tagger/run-l1-l2", json={"asset_ids": [ASSET], "force_rerun": "false"}).status_code == 422


def test_review_qc_and_snapshot_schema():
    with pytest.raises(ValidationError):
        wire.SplitRatios(train=1, val=1, blind_heldout_eval=0)
    assert wire.SplitRatios(train=0.8, val=0.1, blind_heldout_eval=0.1)
    with pytest.raises(ValidationError):
        wire.ArenaVerdict(blind_pair_token="token", winner="tie", dimension_scores={}, decisive_factors=[])
    common = {"task_id": "t", "mode": "arena", "lease_expires_at": datetime.now(timezone.utc)}
    with pytest.raises(ValidationError):
        wire.TaskResponse(**common, payload={"items": [{"model_id": "explicit"}]})
    assert wire.TaskResponse(**common, payload={"items": [{"label": "left"}]})


def test_registered_operations_and_events(client):
    client.app.state.operations["next_task"] = lambda *args: None
    assert client.get("/v2/workbench/next-task?reviewer_id=r").status_code == 204
    client.app.state.operations["tagger"] = lambda p: {"job_id": "j", "workflow_ids": {p.asset_ids[0]: "wf"}}
    result = client.post("/v2/tagger/run-l1-l2", json={"asset_ids": [ASSET]})
    assert result.status_code == 202 and result.json()["workflow_ids"][ASSET] == "wf"

    async def events(reviewer_id):
        yield {"event": "CALIBRATION_ALERT", "data": {"reviewer_id": reviewer_id}}

    client.app.state.workbench_events = events
    with client.websocket_connect("/v2/ws/workbench?reviewer_id=r") as ws:
        assert ws.receive_json() == {"event": "CALIBRATION_ALERT", "data": {"reviewer_id": "r"}}


def test_s3_keys_and_public_url_signatures(config, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "localtest")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "localtestingonly")
    cloud = StorageConfig(config.import_root, config.data_root, "http://minio:9000", "http://127.0.0.1:19000")
    with TestClient(create_app(cloud)) as http:
        saved = {}
        uploader = http.app.state.assets.objects.internal
        def record_upload(filename, bucket, key, ExtraArgs):
            saved[key] = (bucket, Path(filename).read_bytes(), ExtraArgs["ContentType"])
        monkeypatch.setattr(uploader, "upload_file", record_upload)
        image = photo(config.import_root / "s.jpg")
        asset = send(http, [source(image)]).json()["accepted"][0]["asset_id"]
        media = http.get("/v2/assets/" + asset).json()["media_urls"]
        for kind in ("original", "preview_webp"):
            parsed = urlsplit(media[kind])
            assert parsed.netloc == "127.0.0.1:19000"
            assert parse_qs(parsed.query)["X-Amz-Expires"] == ["3600"]
            bucket, key = parsed.path.lstrip("/").split("/", 1)
            assert saved[key][0] == bucket == "agm-assets"
        assert next(v for k, v in saved.items() if k.startswith("raw/"))[1] == image.read_bytes()


def test_failed_upload_is_retryable(config, monkeypatch):
    from boto3.exceptions import S3UploadFailedError
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "local")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "localtestingonly")
    cloud = StorageConfig(config.import_root, config.data_root, "http://minio:9000", "http://localhost:19000")
    batch = [source(photo(config.import_root / "retry.png"))]
    with TestClient(create_app(cloud)) as http:
        uploader = http.app.state.assets.objects.internal
        def fail_preview(filename, bucket, key, ExtraArgs):
            if key.startswith("previews/"):
                raise S3UploadFailedError("unavailable")
        monkeypatch.setattr(uploader, "upload_file", fail_preview)
        assert send(http, batch).status_code == 503
        monkeypatch.setattr(uploader, "upload_file", lambda *args, **kwargs: None)
        assert len(send(http, batch).json()["accepted"]) == 1
        assert len(send(http, batch).json()["duplicates"]) == 1

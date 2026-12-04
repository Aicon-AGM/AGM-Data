"""Independent compatibility checks against the two source documents.

Fixtures are the blueprint's §3.1 JSON example and a hand transcription of the
interface tables. They are deliberately independent of the schema exporter.
Downstream success shapes are checked here as interfaces, not executed jobs.
"""

import hashlib
import json
from numbers import Real
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from agm_tagger.main import app, create_app
from agm_tagger.models import (
    CanonicalAssetRecordV2, ConflictFlag, ContentCall, GroundingDetection, GroundingRequest,
    L1OperatorInput, L1OperatorOutput, LookSpecInput, ShardReceipt, VLMRequest, VLMResponse,
)
from agm_tagger.storage import StorageConfig


FIXTURES = Path(__file__).parent / "fixtures"
TABLES = json.loads((FIXTURES / "interface_chapter_1.json").read_text(encoding="utf-8"))


def resolved(document, schema):
    if "$ref" in schema:
        path = schema["$ref"].removeprefix("#/").split("/")
        for part in path:
            document = document[part]
        return document
    return schema


def same_document_value(expected, actual):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            same_document_value(expected[key], actual[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(expected, actual, strict=True):
            same_document_value(a, b)
    elif isinstance(expected, Real) and not isinstance(expected, bool):
        # Coordinates serialize at the documented float32 precision.
        assert actual == pytest.approx(expected, rel=1e-7)
    else:
        assert actual == expected


def test_blueprint_asset_3_1_all_fields_round_trip():
    original = json.loads((FIXTURES / "blueprint_3_1_asset.json").read_text(encoding="utf-8"))
    # The printed example abbreviates its hash. Reject that as a live identifier.
    with pytest.raises(ValidationError):
        CanonicalAssetRecordV2.model_validate(original)
    original["asset_id"] = "sha256:" + hashlib.sha256(b"test").hexdigest()
    final = CanonicalAssetRecordV2.model_validate(original).model_dump(mode="json", exclude_unset=True)
    # Migration of the older §3.1 spelling to the precise §1.2 spelling.
    for entity in original["layer3_content_grounded"]["grounded_entities"]:
        assert entity["verified_by"] == "op06_grounder"
        entity["verified_by"] = "op06_direct"
    bucket_error = final["media_meta"].pop("aspect_ratio_relative_error")
    w, h = original["media_meta"]["width"], original["media_meta"]["height"]
    bw, bh = map(int, final["media_meta"]["aspect_bucket"].split(":"))
    assert bucket_error == pytest.approx((w/h) / (bw/bh) - 1)
    assert original["layer1_optical_physics"]["focal_bucket"] == "standard(35-55)"
    original["layer1_optical_physics"]["focal_bucket"] = "standard(35-70)"
    same_document_value(original, final)


@pytest.mark.parametrize("operator,fields", TABLES["operators"].items())
def test_operator_1_1_required_payload_and_envelope(operator, fields):
    schema = L1OperatorOutput.model_json_schema()
    mapping = schema["discriminator"]["mapping"]
    assert mapping.keys() == TABLES["operators"].keys()
    report = resolved(schema, {"$ref": mapping[operator]})
    assert set(report["properties"]) == {"operator_id", "operator_version", "elapsed_ms", "payload", "artifact_uris"}
    payload = resolved(schema, report["properties"]["payload"])
    assert set(payload["properties"]) == set(payload["required"]) == set(fields)


def test_operator_nested_protocols_1_1():
    schema = L1OperatorOutput.model_json_schema()
    def payload(op):
        container = resolved(schema, {"$ref": schema["discriminator"]["mapping"][op]})
        return resolved(schema, container["properties"]["payload"])["properties"]

    assert set(L1OperatorInput.model_fields) == {"asset_id", "image_uri", "upstream_artifacts", "runtime_seed"}
    assert set(GroundingRequest.model_fields) == {"image_uri", "phrases"}
    assert set(GroundingDetection.model_fields) == {"phrase", "bbox_norm", "conf", "mask_iou"}
    assert set(resolved(schema, payload("OP-03")["luma_percentiles"])["required"]) == {"p02", "p10", "p50", "p90", "p98"}
    hand = resolved(schema, payload("OP-07")["hands"]["items"])
    assert set(hand["required"]) == {"hand_idx", "bbox_norm", "kpt_conf", "mano_mesh_err", "local_blur_ratio", "hand_visibility_state"}
    alternatives = hand["properties"]["hand_visibility_state"]["anyOf"]
    assert {"type": "null"} in alternatives
    assert set(next(item["enum"] for item in alternatives if "enum" in item)) == {
        "0_TYPE_A_TOPOLOGY_ERROR", "0_CHEAT_SELECTIVE_HAND_BLUR", "U_CONTROLLED_OPTICAL_DEGRADATION", "2_READABLE_ANATOMY_OK",
    }
    for op, field, size in (("OP-08", "ada_dinov2_vec", 1024), ("OP-10", "sscd_copy_vec", 512), ("OP-10", "bg_scene_vec", 768)):
        vec = payload(op)[field]
        assert vec["minItems"] == vec["maxItems"] == size
    style_variants = payload("OP-09")["pos_free_style_vec"]["anyOf"]
    assert {(s["minItems"], s["maxItems"]) for s in style_variants} == {(768, 768), (1024, 1024)}
    face = resolved(schema, payload("OP-10")["face_embeddings"]["items"])
    assert set(face["required"]) == {"bbox_norm", "vec"}
    assert face["properties"]["vec"]["minItems"] == face["properties"]["vec"]["maxItems"] == 512
    assert set(resolved(schema, payload("OP-12")["ocr_boxes"]["items"])["required"]) == {"text", "bbox_norm", "conf"}


def test_vlm_1_2_and_receipt_1_4():
    assert set(VLMRequest.model_fields) == {"model_profile", "image_uris", "system_prompt", "user_payload", "enable_thinking", "max_thinking_tokens", "response_json_schema", "temperature"}
    assert set(VLMResponse.model_fields) == {"raw_thinking", "parsed_json", "model_id", "prompt_sha256", "usage_tokens"}
    request = VLMRequest.model_json_schema()["properties"]
    assert request["enable_thinking"]["default"] is False
    assert request["temperature"]["default"] == 0.0
    assert request["max_thinking_tokens"]["default"] == 512
    assert request["model_profile"]["minLength"] == 1
    assert set(ContentCall.model_fields) == {"caption_destylized_pure", "caption_optical_structured", "candidate_entities"}
    assert set(ConflictFlag.model_fields) == {"rule_id", "severity", "evidence"}
    assert set(ConflictFlag.model_json_schema()["properties"]["severity"]["enum"]) == {"BLOCK_TO_HUMAN", "AUTO_FIX_AND_LOG"}
    assert set(ShardReceipt.model_fields) == {"shard_id", "input_sha256", "output_sha256", "counts", "pipeline_git_sha", "config_sha256", "elapsed_ms"}


@pytest.mark.parametrize("route,contract", TABLES["endpoints"].items())
def test_rest_1_3_declared_success_and_error_interfaces(route, contract):
    method, status, request_fields, response_fields = contract
    document = app.openapi()
    operation = document["paths"][route][method]
    if method == "post":
        request = operation["requestBody"]["content"]["application/json"]["schema"]
        assert set(resolved(document, request)["properties"]) == set(request_fields)
    else:
        assert {x["name"] for x in operation["parameters"]} == set(request_fields)
    success = operation["responses"][str(status)]["content"]["application/json"]["schema"]
    assert set(response_fields) <= set(resolved(document, success)["properties"])
    if route == "/v2/workbench/next-task":
        assert "204" in operation["responses"]
    for code, response in operation["responses"].items():
        if int(code) >= 400:
            shape = resolved(document, response["content"]["application/json"]["schema"])
            assert set(shape["required"]) == {"error_code", "message", "request_id", "details"}
            choices = resolved(document, shape["properties"]["error_code"])
            assert set(TABLES["error_codes"]) <= set(choices["enum"])


def test_look_1_2_and_blueprint_cross_image_threshold():
    ids = ["sha256:" + ch * 64 for ch in "123456"]
    regions = [{"asset_id": item, "bbox_norm": [0.1, 0.2, 0.4, 0.5]} for item in ids]
    def data(refs, evidence):
        return dict(look_name="冷青轮廓光", asset_ids=refs,
                    invariant_anchors=[dict(dim="light_quality", desc="肩缘呈窄亮边", evidence_regions=evidence)],
                    non_invariant_distractors=[])
    assert LookSpecInput.model_validate(data(ids[:3], regions[:2]))
    assert LookSpecInput.model_validate(data(ids, regions[:4]))
    for ref_ids, evidence in ((ids[:2], regions[:2]), (ids[:3], [regions[0], regions[0]]), (ids, regions[:3])):
        with pytest.raises(ValidationError):
            LookSpecInput.model_validate(data(ref_ids, evidence))


def test_websocket_1_3_reviewer_subscription_and_messages(tmp_path):
    application = create_app(StorageConfig(tmp_path / "imports", tmp_path / "state"))
    async def events(reviewer):
        assert reviewer == "r7"
        for name in TABLES["ws_events"]:
            yield {"event": name, "data": {"sequence": 1}}
    application.state.workbench_events = events
    with TestClient(application) as client, client.websocket_connect("/v2/ws/workbench?reviewer_id=r7") as socket:
        for name in TABLES["ws_events"]:
            assert socket.receive_json() == {"event": name, "data": {"sequence": 1}}

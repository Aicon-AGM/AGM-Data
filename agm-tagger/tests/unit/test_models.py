from datetime import timedelta

import pytest
from jsonschema import Draft202012Validator
from pydantic import TypeAdapter, ValidationError

from agm_tagger.models import (
    AssetId, BBoxNorm, CanonicalAssetRecordV2, ConflictFlag, ContentCall, EnumCall,
    L1OperatorInput, L1OperatorOutput, LookSpecCardV2, LookSpecInput, ShardReceipt,
    VLMRequest, VLMResponse, seed_from_asset_id,
)
from agm_tagger.models.assets import CanonicalPercentiles, GroundedEntity, OpticalPhysics
from agm_tagger.models.probes import HandAnatomy, LumaPercentiles, StructureEncoding, StyleEncoding


IDS = ["sha256:" + digit * 64 for digit in "123456789"]
BOX = [0.1, 0.2, 0.4, 0.8]
ENTITY = {"phrase": "mask", "bbox_norm": BOX, "conf": 0.61, "verified_by": "op06_direct"}


@pytest.mark.parametrize("value", ["sha256:" + "A" * 64, "a" * 64, "sha256:11", IDS[0] + "x"])
def test_asset_identifier(value):
    with pytest.raises(ValidationError):
        TypeAdapter(AssetId).validate_python(value)


@pytest.mark.parametrize("box", [
    [0, 0, 2, 1], [0.2, 0, 0.1, 1], [0, 0, 1, 0], [0, 1], [0, 0, 1, float("nan")],
    [0.5000000001, 0.2, 0.5000000002, 0.8], [False, 0, 1, 1],
])
def test_invalid_boxes(box):
    with pytest.raises(ValidationError):
        TypeAdapter(BBoxNorm).validate_python(box)


def test_bbox_round_trip():
    adapter = TypeAdapter(BBoxNorm)
    box = adapter.validate_python(BOX)
    assert box == pytest.approx(BOX)
    assert adapter.validate_json(adapter.dump_json(box)) == box


def test_ingested_asset_has_no_unmeasured_scores_or_labels():
    item = CanonicalAssetRecordV2(
        asset_id=IDS[0],
        lineage={"source_type": "real_editorial_shoot", "shoot_id": "a", "created_at_utc": "2026-12-02T16:03:00+08:00"},
        media_meta={"uri_original": "s3://agm-assets/raw/1.jpg", "width": 800, "height": 1000, "aspect_bucket": "4:5", "megapixels": 0.8},
    )
    assert item.lineage.created_at_utc.utcoffset() == timedelta(0)
    assert item.lineage.created_at_utc.hour == 8
    assert item.layer4_integrity_and_scores is None
    assert item.data_hygiene.has_watermark is None
    assert item.data_hygiene.split_lock is None
    assert item.media_meta.exif_raw is None
    assert CanonicalAssetRecordV2.model_validate_json(item.model_dump_json()) == item


def test_complete_record_shape_is_stable():
    canonical = CanonicalAssetRecordV2.model_json_schema()
    assert set(canonical["properties"]) == {
        "schema_version", "status", "asset_id", "lineage", "data_hygiene", "media_meta", "layer1_optical_physics",
        "layer2_directorial", "layer3_content_grounded", "layer4_integrity_and_scores", "vector_refs",
    }
    assert canonical["$defs"]["MaterialRegion"]["properties"].keys() == {"tag", "region_bbox_norm"}
    assert set(canonical["$defs"]["AntiCheatFlags"]["properties"]) == {
        "cheat_hand_hiding", "cheat_bg_only_tinting", "cheat_cutout_pasting", "cheat_reference_plagiarism",
    }
    with pytest.raises(ValidationError):
        OpticalPhysics(motion_class="high_quality")
    with pytest.raises(ValidationError):
        OpticalPhysics(undocumented=1)


def test_gate_evidence_and_grounding_boundaries():
    entity = GroundedEntity.model_validate({**ENTITY, "verified_by": "op06_grounder", "conf": 0.60})
    assert entity.verified_by == "op06_direct"
    with pytest.raises(ValidationError):
        GroundedEntity.model_validate({**ENTITY, "conf": 0.59999})
    assert GroundedEntity.model_validate({**ENTITY, "verified_by": "zoom_reverified", "conf": 0.30})
    with pytest.raises(ValidationError):
        GroundedEntity.model_validate({**ENTITY, "verified_by": "zoom_reverified", "conf": 0.29})
    with pytest.raises(ValidationError):
        ConflictFlag(rule_id="C-29", severity="BLOCK_TO_HUMAN", evidence={"p50": 0.7})


def test_luma_requires_order_and_measured_quintet():
    compact = dict(p02=0.02, p50=0.5, p98=0.98)
    assert CanonicalPercentiles(**compact)
    with pytest.raises(ValidationError):
        LumaPercentiles(**compact)
    with pytest.raises(ValidationError):
        LumaPercentiles(**compact, p10=0.8, p90=0.9)


def look_payload(n=3):
    return {
        "look_name": "轮廓软逆光", "asset_ids": IDS[:n],
        "invariant_anchors": [{"dim": "light_quality", "desc": "头肩外缘有窄亮边",
                               "evidence_regions": [{"asset_id": id_, "bbox_norm": BOX} for id_ in IDS[:2]]}],
        "non_invariant_distractors": [{"asset_id": IDS[0], "bbox_norm": BOX, "label": "面具"}],
    }


def test_look_success_includes_no_speculative_identity_approval():
    card = LookSpecCardV2(**look_payload(), look_spec_card_id="look-a", style_cluster_id=None, cross_shoot_verified=False)
    assert not card.cross_shoot_verified
    with pytest.raises(ValidationError):
        LookSpecInput.model_validate({**look_payload(), "cross_shoot_verified": True})


@pytest.mark.parametrize("problem", ["outside", "duplicate_member", "duplicate_region", "distractor", "too_few", "two_of_four"])
def test_look_requires_consensus_evidence_in_distinct_member_images(problem):
    data = look_payload(4 if problem == "two_of_four" else 3)
    if problem == "outside":
        data["invariant_anchors"][0]["evidence_regions"][0]["asset_id"] = IDS[6]
    elif problem == "duplicate_member":
        data["asset_ids"][2] = IDS[0]
    elif problem == "duplicate_region":
        data["invariant_anchors"][0]["evidence_regions"][1]["asset_id"] = IDS[0]
    elif problem == "distractor":
        data["non_invariant_distractors"][0]["asset_id"] = IDS[6]
    elif problem == "too_few":
        data["asset_ids"] = IDS[:2]
    with pytest.raises(ValidationError):
        LookSpecInput.model_validate(data)


def test_discriminated_probe_reports_and_required_artifacts():
    schema = L1OperatorOutput.model_json_schema()
    assert list(schema["discriminator"]["mapping"]) == [f"OP-{number:02d}" for number in range(1, 13)]
    payload = dict(highlight_lab_ab=[0, 0], midtone_lab_ab=[0, 0], shadow_lab_ab=[0, 0],
                   chroma_std=0, chroma_p95=0, is_monochrome_hard=True, cct_kelvin_est=6500)
    result = {"operator_id": "OP-01", "payload": payload, "operator_version": "0.1.0",
              "elapsed_ms": 7, "artifact_uris": {"lab_heatmap_webp": "s3://a/b.webp"}}
    assert L1OperatorOutput.model_validate(result).model_dump(mode="json") == result
    with pytest.raises(ValidationError):
        L1OperatorOutput.model_validate({**result, "operator_id": "OP-02"})
    with pytest.raises(ValidationError):
        L1OperatorOutput.model_validate({**result, "artifact_uris": {}})


def test_image_seed_determinism():
    seed = seed_from_asset_id(IDS[0])
    values = {"asset_id": IDS[0], "image_uri": "s3://agm-assets/raw/img.jpg", "runtime_seed": seed}
    assert L1OperatorInput.model_validate(values).runtime_seed == seed
    with pytest.raises(ValidationError):
        L1OperatorInput.model_validate({**values, "runtime_seed": seed ^ 1})


def test_payload_dimensions_and_norm():
    assert StructureEncoding(ada_dinov2_vec=[1.0] + [0.0] * 1023, spatial_dino_vec=[1.0])
    for dimension in (768, 1024):
        assert StyleEncoding(pos_free_style_vec=[1.0] + [0.0] * (dimension - 1), backend_version="v1")
    for vector in ([1.0], [0.0] * 768, [float("nan")] * 1024):
        with pytest.raises(ValidationError):
            StyleEncoding(pos_free_style_vec=vector, backend_version="v1")


def test_hand_indices_are_unique():
    hand = {"hand_idx": 0, "bbox_norm": BOX, "kpt_conf": 0.84, "mano_mesh_err": 0.12, "local_blur_ratio": 1.2,
            "hand_visibility_state": "U_CONTROLLED_OPTICAL_DEGRADATION"}
    assert HandAnatomy(hands=[hand])
    with pytest.raises(ValidationError):
        HandAnatomy(hands=[hand, hand])


def test_receipt_outcomes_are_exhaustive():
    values = dict(shard_id="1", input_sha256="a" * 64, output_sha256="b" * 64, pipeline_git_sha="a1b2c3d4", config_sha256="c" * 64, elapsed_ms=48)
    assert ShardReceipt(**values, counts={"total": 3, "ok": 1, "filtered": 1, "dlq": 1})
    with pytest.raises(ValidationError):
        ShardReceipt(**values, counts={"total": 2, "ok": 2, "filtered": 1, "dlq": 0})


def test_model_protocol_handles_zoom_and_unknown_labels():
    request = VLMRequest(model_profile="cold_start_qwen35_9b", image_uris=["full", "detail"],
                         system_prompt="inspect", user_payload={}, response_json_schema=ContentCall.model_json_schema())
    assert request.enable_thinking is False
    assert request.max_thinking_tokens == 512
    assert EnumCall.model_validate(dict.fromkeys(EnumCall.model_fields)).motion_class is None


@pytest.mark.parametrize("model", [
    CanonicalAssetRecordV2, L1OperatorInput, L1OperatorOutput, LookSpecCardV2, VLMRequest,
    VLMResponse, ContentCall, EnumCall, ConflictFlag, ShardReceipt,
])
def test_public_schema_valid_json_schema(model):
    Draft202012Validator.check_schema(model.model_json_schema())

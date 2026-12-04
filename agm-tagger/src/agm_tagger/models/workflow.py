"""Contracts passed between the model server, reviewers and shard writers."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, StrictBool, model_validator
from typing_extensions import Self

from .assets import CameraElevation, Framing, Gaze, LightQuality, MaterialTag, PoseEnergy, SetComplexity, ShotScale
from .common import AssetId, BBoxNorm, ContractModel, Count, Digest, Motion, Text


class EvidenceRegion(ContractModel):
    asset_id: AssetId
    bbox_norm: BBoxNorm


class InvariantAnchor(ContractModel):
    dim: Text
    desc: Text
    evidence_regions: Annotated[list[EvidenceRegion], Field(min_length=2)]


class Distractor(EvidenceRegion):
    label: Text


class LookSpecInput(ContractModel):
    look_name: Text
    asset_ids: Annotated[list[AssetId], Field(min_length=3, max_length=8)]
    invariant_anchors: Annotated[list[InvariantAnchor], Field(min_length=1)]
    non_invariant_distractors: list[Distractor]

    @model_validator(mode="after")
    def validate_evidence(self) -> Self:
        members = set(self.asset_ids)
        if len(members) != len(self.asset_ids):
            raise ValueError("asset_ids in one Look must be distinct")
        for anchor in self.invariant_anchors:
            evidence = {region.asset_id for region in anchor.evidence_regions}
            if not evidence.issubset(members):
                raise ValueError("invariant evidence references an asset outside the Look")
            if 3 * len(evidence) < 2 * len(members):
                raise ValueError("each invariant needs visible evidence in at least 2/3 of distinct references")
        if any(item.asset_id not in members for item in self.non_invariant_distractors):
            raise ValueError("distractor evidence references an asset outside the Look")
        return self


class LookSpecCardV2(LookSpecInput):
    look_spec_card_id: Text
    style_cluster_id: Text | None
    cross_shoot_verified: StrictBool


ModelProfile = Text


class VLMRequest(ContractModel):
    model_profile: ModelProfile
    # Two inputs are a documented special case: a full-frame preview and a detail crop.
    image_uris: Annotated[list[Text], Field(min_length=1, max_length=8)]
    system_prompt: Text
    user_payload: dict[str, JsonValue]
    enable_thinking: StrictBool = False
    max_thinking_tokens: Count = 512
    response_json_schema: Annotated[dict[str, JsonValue], Field(min_length=1)]
    temperature: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0


class VLMResponse(ContractModel):
    raw_thinking: str | None
    parsed_json: dict[str, JsonValue]
    model_id: Text
    prompt_sha256: Digest
    usage_tokens: dict[str, Count]


class CandidateEntity(ContractModel):
    phrase: Text
    region_hint: Text


class ContentCall(ContractModel):
    caption_destylized_pure: Text
    caption_optical_structured: Text
    candidate_entities: list[CandidateEntity]


class EnumCall(ContractModel):
    # These keys are required; a field with insufficient visual evidence takes null.
    shot_scale: ShotScale | None
    framing_grammar: list[Framing] | None
    camera_elevation: CameraElevation | None
    pose_energy: PoseEnergy | None
    gaze_direction: Gaze | None
    set_complexity: SetComplexity | None
    material_light_interactions: list[MaterialTag] | None
    light_quality: LightQuality | None
    motion_class: Motion | None


class ReceiptCounts(ContractModel):
    total: Count
    ok: Count
    filtered: Count
    dlq: Count

    @model_validator(mode="after")
    def sum_matches(self) -> Self:
        if self.ok + self.filtered + self.dlq != self.total:
            raise ValueError("shard outcome counts must sum to total")
        return self


class ShardReceipt(ContractModel):
    shard_id: Text
    input_sha256: Digest
    output_sha256: Digest
    counts: ReceiptCounts
    pipeline_git_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{7,64}$")]
    config_sha256: Digest
    elapsed_ms: Count

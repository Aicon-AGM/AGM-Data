"""Public HTTP and WebSocket wire types."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import Field, JsonValue, StrictBool, StrictInt, model_validator
from typing_extensions import Self

from .models import AssetId, AssetStatus, BBoxNorm, CanonicalAssetRecordV2, ContractModel, LookSpecInput, ReviewScore
from .models.common import Text, Unit

ReviewMode = Literal["single", "look", "arena", "curated_pair"]
ModelMode = Literal["cold_start_single", "final_consensus", "distilled_fast"]
ErrorCode = Literal[
    "ERR_INVALID_IMAGE", "ERR_SCHEMA_VALIDATION", "ERR_L1_TIMEOUT", "ERR_L2_PARSE_FAIL",
    "ERR_RULE_CONFLICT_UNRESOLVED", "ERR_TASK_LOCK_CONFLICT", "ERR_CALIBRATION_REQUIRED",
    "ERR_BLIND_SPLIT_LEAK", "ERR_INSUFFICIENT_LOOK_REFS", "ERR_NOT_FOUND", "ERR_HTTP",
    "ERR_INTERNAL", "ERR_SERVICE_UNAVAILABLE",
]


class APIError(ContractModel):
    error_code: ErrorCode
    message: Text
    request_id: Text
    details: dict[str, JsonValue]


class IngestItem(ContractModel):
    source_uri: Annotated[str, Field(min_length=1, max_length=4096)]
    source_type: Text
    shoot_id: Text
    photographer_id: Text | None = None


class IngestRequest(ContractModel):
    items: Annotated[list[IngestItem], Field(min_length=1, max_length=500)]


class Accepted(ContractModel):
    asset_id: AssetId
    status: AssetStatus


class Rejected(ContractModel):
    uri: str
    error_code: ErrorCode


class IngestResponse(ContractModel):
    batch_id: Text
    accepted: list[Accepted]
    duplicates: list[AssetId]
    rejected: list[Rejected]


class MediaURLs(ContractModel):
    preview_webp: str | None = None
    original: str | None = None
    depth_webp: str | None = None
    lab_heatmap_webp: str | None = None
    boundary_diff_webp: str | None = None
    fft_preview_webp: str | None = None


class AssetResponse(ContractModel):
    record: CanonicalAssetRecordV2
    media_urls: MediaURLs


class RunRequest(ContractModel):
    asset_ids: Annotated[list[AssetId], Field(min_length=1)]
    l2_mode: ModelMode = "cold_start_single"
    force_rerun: StrictBool = False

    @model_validator(mode="after")
    def unique_assets(self) -> Self:
        if len(self.asset_ids) != len(set(self.asset_ids)):
            raise ValueError("duplicate asset_ids")
        return self


class RunResponse(ContractModel):
    job_id: Text
    workflow_ids: dict[AssetId, Text]


class TaskResponse(ContractModel):
    task_id: Text
    mode: ReviewMode
    lease_expires_at: datetime
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def hide_control_answers(self) -> Self:
        pending = [self.payload]
        hidden = {"is_honeypot", "gold_answer", "is_repeat", "correct_answer"}
        if self.mode == "arena":
            hidden.update({"model", "model_id", "model_name", "generator", "prompt", "seed"})
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                if hidden.intersection(node):
                    raise ValueError("private task metadata cannot enter the public workbench")
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        return self


class FieldCorrection(ContractModel):
    field: Text
    value: JsonValue
    bbox_norm: BBoxNorm | None = None


class SingleVerdict(ContractModel):
    asset_id: AssetId
    dimension_scores: dict[Text, ReviewScore] = Field(min_length=1)
    corrections: list[FieldCorrection] = Field(default_factory=list)
    decision: Literal["ACCEPT", "REJECT"]


class LookVerdict(LookSpecInput):
    decision: Literal["ACCEPT", "REJECT"]


class SideScores(ContractModel):
    left: ReviewScore
    right: ReviewScore


class ArenaVerdict(ContractModel):
    blind_pair_token: Text
    dimension_scores: dict[Text, SideScores]
    winner: Literal["left", "right", "tie"]
    decisive_factors: list[Text]

    @model_validator(mode="after")
    def required_dimensions(self) -> Self:
        if not {"style_fidelity", "hand_anatomy", "degradation_coherence"} <= self.dimension_scores.keys():
            raise ValueError("arena requires style, hand anatomy and degradation scores")
        return self


class PairChecks(ContractModel):
    gender_age_preserved: StrictBool
    skin_tone_no_drift: StrictBool
    pose_and_hand_intact: StrictBool
    layout_not_collapsed: StrictBool
    target_style_achieved: StrictBool
    no_source_lighting_leak: StrictBool


class CuratedPairVerdict(ContractModel):
    pair_id: AssetId
    checks: PairChecks
    decision: Literal["ACCEPT", "REJECT"]

    @model_validator(mode="after")
    def all_checks_required_to_accept(self) -> Self:
        if self.decision == "ACCEPT" and not all(self.checks.model_dump().values()):
            raise ValueError("acceptance requires all six checks to pass")
        return self


class VerdictRequest(ContractModel):
    task_id: Text
    reviewer_id: Text
    idempotency_key: Text
    elapsed_ms: Annotated[StrictInt, Field(ge=0)]
    mode: ReviewMode
    verdict: SingleVerdict | LookVerdict | ArenaVerdict | CuratedPairVerdict

    @model_validator(mode="after")
    def matching_mode(self) -> Self:
        types = {"single": SingleVerdict, "look": LookVerdict, "arena": ArenaVerdict, "curated_pair": CuratedPairVerdict}
        if not isinstance(self.verdict, types[self.mode]):
            raise ValueError("mode and verdict shape disagree")
        return self


class VerdictResponse(ContractModel):
    task_id: Text
    new_asset_status: AssetStatus
    next_action: Literal["CONTINUE", "ENTER_CALIBRATION"]
    qa_snapshot: dict[str, JsonValue]


class ReviewerMetrics(ContractModel):
    id: Text
    honeypot_acc: Unit | None
    repeat_consistency: Unit | None
    ds_weight: Unit | None
    status: Text


class QAResponse(ContractModel):
    auto_pass_rate: Unit | None
    conflict_breakdown: dict[Text, Annotated[StrictInt, Field(ge=0)]]
    reviewers: list[ReviewerMetrics]
    global_fleiss_kappa: Annotated[float, Field(ge=-1, le=1)] | None


class SplitRatios(ContractModel):
    train: Unit = 0.92
    val: Unit = 0.04
    blind_heldout_eval: Unit = 0.04

    @model_validator(mode="after")
    def sum_to_one(self) -> Self:
        if abs(sum(self.model_dump().values()) - 1) > 1e-8:
            raise ValueError("split ratios must sum to one")
        return self


class SnapshotRequest(ContractModel):
    snapshot_name: Text
    filter_sql_or_predicates: Text | dict[Text, JsonValue]
    split_ratios: SplitRatios = Field(default_factory=SplitRatios)
    output_format: Literal["webdataset_tar", "parquet"]


class SnapshotResponse(ContractModel):
    job_id: Text
    lakefs_branch: Text


class Progress(ContractModel):
    total: Annotated[StrictInt, Field(ge=0)]
    done: Annotated[StrictInt, Field(ge=0)]
    failed_dlq: Annotated[StrictInt, Field(ge=0)]


class JobResponse(ContractModel):
    job_id: Text
    status: Text
    progress: Progress
    funnel_stats: dict[Text, int]
    receipt_uris: list[str]
    dlq_uri: str | None


class WorkbenchEvent(ContractModel):
    event: Literal["JOB_PROGRESS", "CALIBRATION_ALERT", "ARBITRATION_ASSIGNED"]
    data: dict[str, JsonValue]

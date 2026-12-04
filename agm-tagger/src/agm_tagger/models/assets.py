"""Canonical representation at ingestion and after optical, model and human review."""

import math
from typing import Annotated, Literal, get_args

from pydantic import Field, FiniteFloat, JsonValue, PositiveInt, StrictBool, field_validator, model_validator
from typing_extensions import Self

from .common import (
    AssetId, AssetStatus, BBoxNorm, BlurAngle, CCT, ContractModel, Count, LabPair, Motion,
    Nonnegative, Positive, ReviewScore, Score10, Split, Text, Unit, UtcTime,
)

FocalBucket = Literal["ultra_wide(<24)", "wide(24-35)", "standard(35-70)", "portrait_tele(70-105)", "compressed_tele(>=105)"]
AspectBucket = Literal["1:1", "2:3", "3:2", "3:4", "4:3", "9:16", "16:9"]


def aspect_measurement(width: int, height: int) -> tuple[str, float]:
    """Choose by symmetric log distance. Store signed fractional error versus that bucket."""
    ratio = width / height
    def target(label: str) -> float:
        numerator, denominator = label.split(":")
        return int(numerator) / int(denominator)
    label = min(get_args(AspectBucket), key=lambda item: abs(math.log(ratio / target(item))))
    return label, ratio / target(label) - 1
DofBucket = Literal["deep_all_focus", "moderate_dof", "shallow_bokeh", "tilt_shift_selective", "soft_focus_lens"]
LightQuality = Literal[
    "hard_direct_sun", "hard_studio_spot", "hard_on_camera_flash", "soft_diffused_window",
    "soft_overcast_wrap", "rim_backlight_halo", "mixed_practical_ambient",
]
ColorGrading = Literal[
    "neutral_balanced", "monochrome_bw", "warm_amber_overall", "cool_cyan_overall",
    "split_warm_hl_cool_sh", "split_cool_hl_warm_sh", "cross_processed_green_cyan", "tinted_monochrome",
]
ToneCurve = Literal["high_key_airy", "low_key_chiaroscuro", "filmic_s_curve", "lifted_matte_blacks", "bleached_overexposed_hl", "flat_neutral_log"]
Grain = Literal["clean_digital_medium_format", "fine_35mm_luma_grain", "coarse_pushed_film_grain", "halation_bloom", "subtle_lens_flare", "chromatic_aberration", "digital_banding_artifact"]
ToneMapping = Literal["fixed_physical_together", "scene_auto_separate", "hdr_compressed_editorial"]
ShotScale = Literal["extreme_closeup", "closeup_portrait", "medium_bust", "three_quarter_fashion", "full_body_lookbook", "environmental_wide"]
Framing = Literal["center_monumental", "rule_of_thirds_asymmetric", "cropped_head_editorial", "negative_space_dominant", "dutch_angle_tension", "foreground_occlusion_frame"]
CameraElevation = Literal["worm_eye_low", "waist_level_fashion", "eye_level", "high_angle_overhead"]
PoseEnergy = Literal["static_sculptural", "editorial_contraposto", "mid_stride_kinetic", "candid_unposed", "reclining_draped"]
Gaze = Literal["direct_piercing_lens", "averted_off_frame", "downcast_introspective", "eyes_closed_or_obscured"]
SetComplexity = Literal["seamless_studio_backdrop", "architectural_minimal", "lived_in_interior", "urban_street_night", "natural_landscape_raw"]
MaterialTag = Literal["backlit_sheer_translucency", "velvet_light_absorption", "patent_leather_specular", "metallic_anisotropic_sheen", "wet_skin_micro_specular", "matte_wool_micro_texture"]


class Lineage(ContractModel):
    source_type: Text
    shoot_id: Text
    photographer_id: Text | None = None
    model_identity_cluster_id: Text | None = None
    parent_asset_ids: list[AssetId] = Field(default_factory=list)
    synthesis_track: Text | None = None
    pipeline_git_sha: Annotated[str, Field(pattern=r"^[0-9a-f]{7,64}$")] | None = None
    created_at_utc: UtcTime


class DataHygiene(ContractModel):
    has_magazine_typography: StrictBool | None = None
    has_watermark: StrictBool | None = None
    split_lock: Split | None = None


class MediaMeta(ContractModel):
    uri_original: Text
    uri_masks_parquet: Text | None = None
    uri_depth_exr: Text | None = None
    width: PositiveInt
    height: PositiveInt
    aspect_bucket: AspectBucket
    aspect_ratio_relative_error: FiniteFloat
    megapixels: Positive
    color_space: Text | None = None
    exif_raw: dict[str, JsonValue] | None = None

    @model_validator(mode="before")
    @classmethod
    def derive_aspect(cls, values):
        if isinstance(values, dict):
            width, height = values.get("width"), values.get("height")
            if type(width) is int and type(height) is int and min(width, height) > 0:
                bucket, error = aspect_measurement(width, height)
                return {**values, "aspect_bucket": bucket, "aspect_ratio_relative_error": error}
        return values


class CanonicalPercentiles(ContractModel):
    p02: Unit
    p10: Unit | None = None
    p50: Unit
    p90: Unit | None = None
    p98: Unit

    @model_validator(mode="after")
    def ordered(self) -> Self:
        points = [x for x in (self.p02, self.p10, self.p50, self.p90, self.p98) if x is not None]
        if points != sorted(points):
            raise ValueError("luminance percentiles must be non-decreasing")
        return self


class OpticalPhysics(ContractModel):
    focal_equiv_mm: Positive | None = None
    focal_bucket: FocalBucket | None = None
    dof_bucket: DofBucket | None = None
    fg_bg_depth_sep: FiniteFloat | None = None
    est_bokeh_radius_px: Nonnegative | None = None
    motion_anisotropy_score: Unit | None = None
    dominant_blur_angle_deg: BlurAngle | None = None
    motion_class: Motion | None = None
    key_light_azimuth_deg: FiniteFloat | None = None
    key_light_elevation_deg: FiniteFloat | None = None
    light_quality: LightQuality | None = None
    key_to_fill_ratio_ev: FiniteFloat | None = None
    cct_kelvin_est: CCT | None = None
    color_grading_class: ColorGrading | None = None
    is_monochrome_hard: StrictBool | None = None
    highlight_lab_ab: LabPair | None = None
    midtone_lab_ab: LabPair | None = None
    shadow_lab_ab: LabPair | None = None
    chroma_std: Nonnegative | None = None
    tone_curve_class: ToneCurve | None = None
    luma_percentiles: CanonicalPercentiles | None = None
    grain_class: Grain | None = None
    chroma_luma_noise_ratio: Nonnegative | None = None
    halation_score: Nonnegative | None = None
    tone_mapping_strategy: ToneMapping | None = None
    controlled_degradation_exemptions: list[Text] | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_focal_bucket(cls, values):
        if not isinstance(values, dict):
            return values
        mm = values.get("focal_equiv_mm")
        if type(mm) in (int, float) and 0 < mm < math.inf:
            index = sum(mm >= edge for edge in (24, 35, 70, 105))
            return {**values, "focal_bucket": get_args(FocalBucket)[index]}
        old = {"standard(35-55)": "standard(35-70)", "compressed_tele(>105)": "compressed_tele(>=105)"}
        bucket = values.get("focal_bucket")
        if isinstance(bucket, str) and bucket in old:
            return {**values, "focal_bucket": old[bucket]}
        return values


class MaterialRegion(ContractModel):
    tag: MaterialTag
    region_bbox_norm: BBoxNorm


class Directorial(ContractModel):
    subject_area_ratio: Unit | None = None
    shot_scale: ShotScale | None = None
    framing_grammar: list[Framing] | None = None
    camera_elevation: CameraElevation | None = None
    pose_energy: PoseEnergy | None = None
    gaze_direction: Gaze | None = None
    set_complexity: SetComplexity | None = None
    material_light_interactions: list[MaterialRegion] | None = None
    look_spec_card_id: Text | None = None


class ConflictFlag(ContractModel):
    rule_id: Annotated[str, Field(pattern=r"^C-(0[1-9]|1[0-9]|2[0-8])$")]
    severity: Literal["BLOCK_TO_HUMAN", "AUTO_FIX_AND_LOG"]
    evidence: Annotated[dict[str, JsonValue], Field(min_length=1)]


class GroundedEntity(ContractModel):
    phrase: Text
    bbox_norm: BBoxNorm
    conf: Unit
    verified_by: Literal["op06_direct", "zoom_reverified"]

    @field_validator("verified_by", mode="before")
    @classmethod
    def read_design_example(cls, value: object) -> object:
        # Earlier records used this spelling for the same direct grounding result.
        return "op06_direct" if value == "op06_grounder" else value

    @model_validator(mode="after")
    def evidence_threshold(self) -> Self:
        threshold = 0.6 if self.verified_by == "op06_direct" else 0.3
        if self.conf < threshold:
            raise ValueError("grounding confidence is below the threshold for this verification method")
        return self


class GroundedContent(ContractModel):
    caption_destylized_pure: Text
    caption_optical_structured: Text
    caption_edit_delta: Text | None = None
    grounded_entities: list[GroundedEntity]
    hallucination_rejected_tokens: list[Text]
    cross_layer_conflict_flags: list[ConflictFlag]


class HandAssessment(ContractModel):
    hand_idx: Count
    bbox_norm: BBoxNorm
    state: ReviewScore
    reason: Text
    local_blur_ratio: Nonnegative


class AntiCheatFlags(ContractModel):
    cheat_hand_hiding: StrictBool | None = None
    cheat_bg_only_tinting: StrictBool | None = None
    cheat_cutout_pasting: StrictBool | None = None
    cheat_reference_plagiarism: StrictBool | None = None


class ReviewProvenance(ContractModel):
    tier: Text
    fleiss_kappa: Annotated[float, Field(ge=-1, le=1)] | None = None
    adjudicator_id: Text | None = None
    reviewed_at_utc: UtcTime


class IntegrityAndScores(ContractModel):
    hand_assessment: list[HandAssessment] | None = None
    anti_cheat_flags: AntiCheatFlags | None = None
    aesthetic_52attr_score: Score10 | None = None
    judger_27b_pq_score: Score10 | None = None
    importance_weight_lambda: Nonnegative | None = None
    review_provenance: ReviewProvenance | None = None


class VectorRefs(ContractModel):
    scene_dedup_id: Text | None = None
    ada_dinov2_id: Text | None = None
    pos_free_style_id: Text | None = None
    face_identity_ids: list[Text] | None = None


class CanonicalAssetRecordV2(ContractModel):
    status: AssetStatus = "INGESTED"
    schema_version: Literal["agm.asset.v2.0"] = "agm.asset.v2.0"
    asset_id: AssetId
    lineage: Lineage
    data_hygiene: DataHygiene = Field(default_factory=DataHygiene)
    media_meta: MediaMeta
    layer1_optical_physics: OpticalPhysics | None = None
    layer2_directorial: Directorial | None = None
    layer3_content_grounded: GroundedContent | None = None
    layer4_integrity_and_scores: IntegrityAndScores | None = None
    vector_refs: VectorRefs | None = None

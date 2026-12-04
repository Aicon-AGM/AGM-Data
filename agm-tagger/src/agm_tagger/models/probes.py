"""Typed probe reports; an operator's ID selects its wire payload."""

import hashlib
import math
from typing import Annotated, ClassVar, Generic, Literal, TypeVar, Union

from pydantic import AfterValidator, Field, FiniteFloat, JsonValue, RootModel, StrictBool, field_validator, model_validator
from typing_extensions import Self

from .assets import CanonicalPercentiles
from .common import (
    AssetId, BBoxNorm, BlurAngle, CCT, ContractModel, Count, LabPair,
    Motion, Nonnegative, Text, Unit,
)


def seed_from_asset_id(asset_id: str) -> int:
    return int.from_bytes(hashlib.sha256(asset_id.encode("ascii")).digest()[:4], "big")


class L1OperatorInput(ContractModel):
    asset_id: AssetId
    image_uri: Text
    upstream_artifacts: dict[str, Text] = Field(default_factory=dict)
    runtime_seed: Count

    @model_validator(mode="after")
    def verify_seed(self) -> Self:
        if self.runtime_seed != seed_from_asset_id(self.asset_id):
            raise ValueError("runtime_seed must be derived from the asset identifier")
        return self


class ColorimetrySplit(ContractModel):
    highlight_lab_ab: LabPair
    midtone_lab_ab: LabPair
    shadow_lab_ab: LabPair
    chroma_std: Nonnegative
    chroma_p95: Nonnegative
    is_monochrome_hard: StrictBool
    cct_kelvin_est: CCT | None


class DirectionalMotion(ContractModel):
    motion_anisotropy_score: Unit
    dominant_blur_angle_deg: BlurAngle
    blur_length_px: Nonnegative
    global_lap_var: Nonnegative
    motion_class: Motion


class LumaPercentiles(CanonicalPercentiles):
    p10: Unit = Field(...)
    p90: Unit = Field(...)


class ToneCurveAndGrain(ContractModel):
    luma_percentiles: LumaPercentiles
    shadow_crush_ratio: Unit
    highlight_clip_ratio: Unit
    grain_psd_peak: Nonnegative
    chroma_luma_noise_ratio: Nonnegative
    halation_score: Nonnegative


class DepthAndBokeh(ContractModel):
    depth_map_uri: Annotated[str, Field(pattern=r"\.exr$")]
    depth_preview_webp: Annotated[str, Field(pattern=r"\.webp$")]
    fg_bg_depth_sep: FiniteFloat | None
    fg_lap_sharpness: Nonnegative | None
    bg_lap_sharpness: Nonnegative | None
    est_bokeh_radius_px: Nonnegative | None


class SemanticRegions(ContractModel):
    masks_parquet_uri: Annotated[str, Field(pattern=r"\.parquet$")]
    subject_area_ratio: Unit
    part_area_map: dict[str, Unit]


class GroundingRequest(ContractModel):
    image_uri: Text
    phrases: list[Text]


class GroundingDetection(ContractModel):
    phrase: Text
    bbox_norm: BBoxNorm
    conf: Unit
    mask_iou: Unit | None


class GroundingResult(ContractModel):
    grounded_entities: list[GroundingDetection]


class DetectedHand(ContractModel):
    hand_idx: Count
    bbox_norm: BBoxNorm
    kpt_conf: Unit | None
    mano_mesh_err: Nonnegative | None
    local_blur_ratio: Nonnegative | None
    hand_visibility_state: Literal[
        "0_TYPE_A_TOPOLOGY_ERROR", "0_CHEAT_SELECTIVE_HAND_BLUR",
        "U_CONTROLLED_OPTICAL_DEGRADATION", "2_READABLE_ANATOMY_OK",
    ] | None


class HandAnatomy(ContractModel):
    hands: list[DetectedHand]

    @field_validator("hands")
    @classmethod
    def unique_indices(cls, hands: list[DetectedHand]) -> list[DetectedHand]:
        if len({h.hand_idx for h in hands}) != len(hands):
            raise ValueError("duplicate hand_idx within the same asset")
        return hands


def _unit_vector(values: list[float]) -> list[float]:
    if not math.isclose(math.hypot(*values), 1.0, rel_tol=1e-5):
        raise ValueError("embedding must be L2-normalized")
    return values


Vec512 = Annotated[list[FiniteFloat], Field(min_length=512, max_length=512)]
Vec768 = Annotated[list[FiniteFloat], Field(min_length=768, max_length=768)]
Vec1024 = Annotated[list[FiniteFloat], Field(min_length=1024, max_length=1024)]


class StructureEncoding(ContractModel):
    ada_dinov2_vec: Annotated[Vec1024, AfterValidator(_unit_vector)]
    spatial_dino_vec: Annotated[list[FiniteFloat], Field(min_length=1)]


class StyleEncoding(ContractModel):
    pos_free_style_vec: Annotated[Union[Vec768, Vec1024], AfterValidator(_unit_vector)]
    backend_version: Text


class FaceEncoding(ContractModel):
    bbox_norm: BBoxNorm
    vec: Vec512


class IdentityAndScene(ContractModel):
    face_embeddings: list[FaceEncoding]
    sscd_copy_vec: Vec512
    bg_scene_vec: Vec768


class BoundaryCoherence(ContractModel):
    boundary_cct_jump: Nonnegative | None
    fg_bg_light_angle_diff: Annotated[float, Field(ge=0, le=180)] | None
    fg_bg_grain_psd_l1: Nonnegative | None
    cutout_suspicion_score: Unit | None


class OCRBox(ContractModel):
    text: Text
    bbox_norm: BBoxNorm
    conf: Unit


class OCRWatermarkAndExif(ContractModel):
    ocr_boxes: list[OCRBox]
    has_magazine_typography: StrictBool | None
    has_watermark: StrictBool | None
    raw_exif_dict: dict[str, JsonValue]


Payload = TypeVar("Payload", bound=ContractModel)


class OperatorReport(ContractModel, Generic[Payload]):
    operator_id: str
    operator_version: Text
    elapsed_ms: Count
    payload: Payload
    artifact_uris: dict[str, Text]
    overlay_name: ClassVar[str | None] = None

    @model_validator(mode="after")
    def require_overlay(self) -> Self:
        if self.overlay_name and not self.artifact_uris.get(self.overlay_name, "").endswith(".webp"):
            raise ValueError(f"missing WebP artifact: {self.overlay_name}")
        return self


class Op01(OperatorReport[ColorimetrySplit]):
    operator_id: Literal["OP-01"]
    overlay_name = "lab_heatmap_webp"


class Op02(OperatorReport[DirectionalMotion]):
    operator_id: Literal["OP-02"]
    overlay_name = "fft_preview_webp"


class Op03(OperatorReport[ToneCurveAndGrain]):
    operator_id: Literal["OP-03"]


class Op04(OperatorReport[DepthAndBokeh]):
    operator_id: Literal["OP-04"]


class Op05(OperatorReport[SemanticRegions]):
    operator_id: Literal["OP-05"]


class Op06(OperatorReport[GroundingResult]):
    operator_id: Literal["OP-06"]


class Op07(OperatorReport[HandAnatomy]):
    operator_id: Literal["OP-07"]


class Op08(OperatorReport[StructureEncoding]):
    operator_id: Literal["OP-08"]


class Op09(OperatorReport[StyleEncoding]):
    operator_id: Literal["OP-09"]


class Op10(OperatorReport[IdentityAndScene]):
    operator_id: Literal["OP-10"]


class Op11(OperatorReport[BoundaryCoherence]):
    operator_id: Literal["OP-11"]
    overlay_name = "boundary_diff_webp"


class Op12(OperatorReport[OCRWatermarkAndExif]):
    operator_id: Literal["OP-12"]


ReportVariant = Annotated[
    Union[Op01, Op02, Op03, Op04, Op05, Op06, Op07, Op08, Op09, Op10, Op11, Op12],
    Field(discriminator="operator_id"),
]


class L1OperatorOutput(RootModel[ReportVariant]):
    """Validate the tagged union and serialize to the contract's flat JSON object."""

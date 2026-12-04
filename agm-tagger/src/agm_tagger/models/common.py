"""Wire types shared by asset records, probe workers and HTTP clients."""

import struct
from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
AssetId = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Unit = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Count = Annotated[int, Field(strict=True, ge=0)]
Positive = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
Score10 = Annotated[float, Field(strict=True, ge=0, le=10)]
CCT = Annotated[float, Field(strict=True, ge=1800, le=12000)]
BlurAngle = Annotated[float, Field(strict=True, ge=0, lt=180)]
LabPair = tuple[FiniteFloat, FiniteFloat]
AssetStatus = Literal[
    "INGESTED", "L1_RUNNING", "L1_DONE", "L2_RUNNING", "RULE_CHECKED",
    "AUTO_VERIFIED", "NEEDS_EXPERT_REVIEW", "EXPERT_LOCKED", "REJECTED", "FAILED_DLQ",
]
ReviewScore = Literal["0", "1", "2", "U", "NA"]
Split = Literal["train", "val", "blind_heldout_eval"]
Motion = Literal[
    "frozen_crisp", "subtle_kinetic_edge", "directional_shutter_drag",
    "panning_subject_sharp", "long_exposure_ghosting", "unintentional_defocus",
]


def _as_utc(value: datetime) -> datetime:
    return value.astimezone(timezone.utc)


UtcTime = Annotated[AwareDatetime, AfterValidator(_as_utc)]


def _ordered_float32(box: tuple[float, ...]) -> tuple[float, ...]:
    # Validate after narrowing as well. Distinct JSON decimals may round to one float32.
    coords = struct.unpack("!4f", struct.pack("!4f", *box))
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        raise ValueError("bbox_norm requires x1 < x2 and y1 < y2 at float32 precision")
    return coords


BBoxNorm = Annotated[tuple[Unit, Unit, Unit, Unit], AfterValidator(_ordered_float32)]

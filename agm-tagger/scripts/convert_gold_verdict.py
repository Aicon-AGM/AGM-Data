"""Convert one human's reviewed offline dimensions to SingleVerdict plus source evidence."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Literal

from agm_tagger.http_models import SingleVerdict
from agm_tagger.models import AssetId, BBoxNorm, ContractModel, ReviewScore
from agm_tagger.models.common import Text, UtcTime
from pydantic import Field


class Region(ContractModel):
    bbox_norm: BBoxNorm
    description: Text


class ReadyDimension(ContractModel):
    asset_id: AssetId
    reviewer_id: Text
    filename: Text
    width: int = Field(gt=0, strict=True)
    height: int = Field(gt=0, strict=True)
    entry_status: Literal["READY_FOR_ADJUDICATION"]
    dimension: Literal["hand_anatomy", "degradation_coherence", "content_grounding", "style_fidelity"]
    score: ReviewScore
    probe_classes: list[Text] = Field(min_length=1)
    visible_entities: list[Text] = Field(min_length=1)
    excluded_entities: list[Text]
    motion_context: Text
    expected_route: Literal["HUMAN_REVIEW", "NO_CONFLICT_EXPECTED", "UNDETERMINED"]
    expected_rules: list[Text]
    candidate_context: str
    evidence_regions: list[Region] = Field(min_length=1, max_length=200)
    updated_at_utc: UtcTime


def convert(drafts, asset_id, reviewer, decision, output):
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    dimensions, source_hashes, sizes = {}, [], set()
    for draft in drafts:
        raw = draft.read_bytes()
        doc = json.loads(raw)
        if (not isinstance(doc, dict) or doc.get("schema_version") not in {"agm.gold-draft.v1", "agm.gold-draft.v2"}
                or doc.get("status") != "PERSONAL_DRAFTS_ONLY" or not isinstance(doc.get("entries"), list)):
            raise ValueError(f"unsupported gold notebook export: {draft.name}")
        source_hashes.append({"name": draft.name, "sha256": hashlib.sha256(raw).hexdigest()})
        for row in doc["entries"]:
            if not isinstance(row, dict):
                raise ValueError("draft entry must be an object")
            if (row.get("asset_id"), row.get("reviewer_id")) != (asset_id, reviewer):
                continue
            checked = ReadyDimension.model_validate(row)
            if checked.expected_rules and (checked.expected_route != "HUMAN_REVIEW" or not checked.candidate_context.strip()):
                raise ValueError(f"{checked.dimension} has unresolved rule/route evidence")
            previous = dimensions.get(checked.dimension)
            if previous is not None and previous != row:
                raise ValueError(f"conflicting drafts for {checked.dimension}; explicitly resolve before conversion")
            dimensions[checked.dimension] = row
            sizes.add((checked.width, checked.height))
    if not dimensions or len(sizes) != 1:
        raise ValueError("no matching ready dimensions, or inconsistent asset geometry")
    verdict = SingleVerdict(asset_id=asset_id, decision=decision, dimension_scores={
        dimension: row["score"] for dimension, row in dimensions.items()
    })
    provenance = {"asset_id": asset_id, "reviewer_id": reviewer, "human_decision": decision,
                  "sources": source_hashes, "entries": list(dimensions.values())}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "out"
        stage.mkdir()
        for name, obj in (("verdict.json", verdict.model_dump(mode="json")), ("evidence.json", provenance)):
            (stage / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drafts", nargs="+", type=Path)
    parser.add_argument("--asset-id", required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--decision", required=True, choices=("ACCEPT", "REJECT"), help="human's explicit decision")
    parser.add_argument("--output", required=True, type=Path, help="new directory for verdict and evidence")
    args = parser.parse_args()
    try:
        convert(args.drafts, args.asset_id, args.reviewer, args.decision, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")

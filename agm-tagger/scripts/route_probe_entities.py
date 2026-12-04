"""Route real per-image OP-06 boxes against the exact entity list returned by the VLM."""
import argparse
from pathlib import Path

from pydantic import TypeAdapter

from agm_tagger.coldstart_io import read_json as read, validate_inputs, write_json_once
from agm_tagger.models.common import BBoxNorm
from agm_tagger.models.probes import Op06
from agm_tagger.models.workflow import ContentCall

BOX = TypeAdapter(BBoxNorm)


def raw_phrases(content):
    return list(dict.fromkeys(e.phrase.strip().lower().rstrip(".") for e in content.candidate_entities))


def query_for(phrase, translations):
    query = translations.get(phrase, phrase)
    if isinstance(query, str):
        query = query.strip().lower().rstrip(".").strip()
    if not isinstance(query, str) or not query.isascii() or not any(c.isalpha() for c in query):
        raise ValueError(f"English detector translation required: {phrase!r}")
    return query


def route(row, content, report, query_log, translations=None):
    # The VLM worker serializes the detector queries in lowercase without the final period.
    candidates = raw_phrases(content)
    if query_log.get("threshold", .30) > .30:
        raise ValueError("OP-06 threshold exceeds 0.30; rerun grounding to retain the full zoom band")
    mapping = {p:query_for(p, translations or {}) for p in candidates}
    queries = {q["phrase"]: q for q in query_log["queries"]}
    if (len(queries) != len(query_log["queries"]) or set(mapping.values()) != set(queries)
            or any(d.phrase not in queries for d in report.payload.grounded_entities)):
        raise ValueError(f"{row['number']}: executed phrases differ from VLM content call")
    result = {"number": row["number"], "entities": candidates, "query_map":mapping,
              "original_candidates": [e.model_dump() for e in content.candidate_entities],
              "direct": [], "zoom": [], "no_box": []}
    for index, phrase in enumerate(candidates):
        query = mapping[phrase]
        detections = [v for v in report.payload.grounded_entities if v.phrase == query]
        record = queries[query]
        hits = record.get("hits")
        if len(detections) != record["count"] or (hits is not None and len(hits) != len(detections)):
            raise ValueError(f"{row['number']}: missing detection rows for {phrase}")
        eligible = False
        for k, det in enumerate(detections):
            if det.conf < .30:
                continue
            eligible = True
            entry = {"box_id": f"{row['number']}-{index:02}-{k:02}",
                     "phrase": phrase, "detector_query":query, "bbox_norm": list(det.bbox_norm), "conf": det.conf}
            if hits is not None:
                if "bbox_norm" in hits[k] and det.bbox_norm != BOX.validate_python(hits[k]["bbox_norm"]):
                    raise ValueError(f"{row['number']}: box and query log disagree for {phrase}")
                entry["matched_tokens"] = hits[k]["matched_tokens"]
            result["direct" if det.conf >= .60 else "zoom"].append(entry)
        if not eligible:
            result["no_box"].append(phrase)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--prepare", action="store_true", help="Write the English-only detector inputs")
    args = cli.parse_args()
    root = args.root.resolve()
    translation_path = root / "detector-translations.json"
    translations = read(translation_path) if translation_path.is_file() else {}
    rows = validate_inputs(read(root / "inputs.json"))
    if args.prepare:
        prepared = {}
        for row in rows:
            key = row["asset_id"].removeprefix("sha256:")
            content = ContentCall.model_validate(read(root / "vlm" / key / "content.json"))
            prepared[row["asset_id"]] = list(dict.fromkeys(query_for(p,translations) for p in raw_phrases(content)))
        write_json_once(root / "ground-input-en.json", prepared)
        return
    routes = {}
    manifest = read(root / "ground/manifest.json")
    if (manifest["errors"] or len(manifest["assets"]) != len(rows)
            or set(v["asset_id"] for v in manifest["assets"]) != set(v["asset_id"] for v in rows)
            or any(v["operators"].get("OP-06", {}).get("status") != "ok" for v in manifest["assets"])):
        raise ValueError("incomplete OP-06 run")
    for row in rows:
        asset = row["asset_id"]
        key = asset.removeprefix("sha256:")
        box_dir = root / "ground" / key / "OP-06"
        content = ContentCall.model_validate(read(root / "vlm" / key / "content.json"))
        report = Op06.model_validate(read(box_dir / "report.json"))
        routes[asset] = route(row, content, report, read(box_dir / "queries.json"), translations)
    target = root / "ground/routes.json"
    write_json_once(target, {"assets": routes})
    print("direct", sum(len(a["direct"]) for a in routes.values()),
          "zoom", sum(len(a["zoom"]) for a in routes.values()),
          "no box", sum(len(a["no_box"]) for a in routes.values()))


if __name__ == "__main__":
    main()

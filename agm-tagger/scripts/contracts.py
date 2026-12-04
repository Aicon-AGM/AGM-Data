"""Export reviewable wire schemas or compare them with the reviewed snapshots."""
import argparse
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from agm_tagger import models
from agm_tagger.main import app

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"
PUBLISHED = (
    "CanonicalAssetRecordV2", "LookSpecCardV2", "L1OperatorInput", "L1OperatorOutput",
    "GroundingDetection", "GroundingRequest", "ContentCall", "EnumCall",
    "VLMRequest", "VLMResponse", "ConflictFlag", "ShardReceipt",
)


def schemas():
    for name in PUBLISHED:
        schema = getattr(models, name).model_json_schema()
        Draft202012Validator.check_schema(schema)
        yield name + ".schema.json", schema
    yield "openapi.json", app.openapi()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Explicitly replace contract snapshots")
    args = parser.parse_args()
    differences = []
    for filename, schema in schemas():
        target = CONTRACTS / filename
        if args.write:
            target.write_text(json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")
        elif not target.is_file() or json.loads(target.read_text(encoding="utf-8")) != schema:
            differences.append(filename)
    if differences:
        raise SystemExit("Contract drift: " + ", ".join(differences))
    print(f"{len(PUBLISHED)} JSON Schemas + OpenAPI: {'exported' if args.write else 'match'}")


if __name__ == "__main__":
    main()

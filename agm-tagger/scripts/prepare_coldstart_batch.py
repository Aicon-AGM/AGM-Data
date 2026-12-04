"""Copy the distinct image bytes in a source directory into a new, numbered batch."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from agm_tagger.coldstart_io import validate_inputs, write_json_once
from run_image_probes import IMAGE_EXTENSIONS


def copy_image(source, target):
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as original, target.open("xb") as copy:
        while block := original.read(1024 * 1024):
            digest.update(block)
            size += copy.write(block)
    return digest.hexdigest(), size


def prepare(source, target):
    source = source.resolve(strict=True)
    target = target.parent.resolve() / target.name
    if not source.is_dir():
        raise ValueError("--input must be an image directory")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("source and batch directories must not overlap")
    if os.path.lexists(target):
        raise FileExistsError(f"choose a new batch directory: {target}")
    files = sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                   key=lambda p: p.relative_to(source).as_posix())
    if not files:
        raise ValueError(f"no supported image files under {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-coldstart-", dir=target.parent) as tmp:
        stage = Path(tmp)
        output = stage / "batch"
        copies = output / "input"
        copies.mkdir(parents=True)
        pending = stage / "reading"
        sources_by_digest = defaultdict(list)
        digests_by_number = defaultdict(set)
        sizes = {}
        for path in files:
            if not path.resolve(strict=True).is_relative_to(source):
                raise ValueError(f"source points outside the image directory: {path}")
            digest, size = copy_image(path, pending)
            if digest not in sources_by_digest:
                try:
                    with Image.open(pending) as image:
                        image.verify()
                except (OSError, SyntaxError) as exc:
                    raise ValueError(f"invalid image at {path}: {exc}") from exc
                pending.rename(stage / digest)
            else:
                pending.unlink()
            sizes[digest] = size
            sources_by_digest[digest].append(path.relative_to(source))
            if path.stem.isdecimal():
                digests_by_number[int(path.stem)].add(digest)

        # Leave all source numbers reserved. Only unambiguous aliases claim them.
        rows = []
        next_number = 1
        for digest, aliases in sources_by_digest.items():
            choices = [(int(name.stem), name) for name in aliases if name.stem.isdecimal()
                       and len(digests_by_number[int(name.stem)]) == 1]
            if choices:
                number, representative = min(choices, key=lambda pair: (pair[0], pair[1].as_posix()))
            else:
                while next_number in digests_by_number:
                    next_number += 1
                number, representative = next_number, aliases[0]
                next_number += 1
            filename = f"{number}{representative.suffix.lower()}"
            (stage / digest).rename(copies / filename)
            rows.append({"number": number, "filename": filename, "asset_id": "sha256:" + digest,
                         "bytes": sizes[digest], "source_names": [p.as_posix() for p in aliases]})
        rows.sort(key=lambda row: row["number"])
        write_json_once(output / "inputs.json", validate_inputs(rows))
        if os.path.lexists(target):
            raise FileExistsError(f"batch directory created during preparation: {target}")
        output.rename(target)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Read-only source image directory")
    cli.add_argument("--root", type=Path, required=True, help="New batch directory outside --input")
    args = cli.parse_args()
    rows = prepare(args.input, args.root)
    print(f"{len(rows)} distinct images from {sum(len(row['source_names']) for row in rows)} source files; "
          f"manifest: {args.root / 'inputs.json'}")


if __name__ == "__main__":
    main()

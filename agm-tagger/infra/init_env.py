"""Create the private Compose .env once. Re-running never changes live credentials."""
import argparse
import os
import secrets
from pathlib import Path


def initialize(project: Path) -> Path:
    template = (project / ".env.example").read_text(encoding="utf-8")
    lines = []
    for line in template.splitlines():
        if line and not line.startswith("#") and line.endswith("="):
            line += secrets.token_hex(32)
        lines.append(line)
    destination = project / ".env"
    (project / "imports").mkdir(exist_ok=True)
    with open(destination, "x", encoding="utf-8", newline="\n", opener=private_file) as handle:
        handle.write("\n".join(lines) + "\n")
    return destination


def private_file(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        print(f"Created {initialize(args.project)} and imports/")
    except FileExistsError:
        parser.exit(1, "An .env already exists. Existing credentials were kept.\n")

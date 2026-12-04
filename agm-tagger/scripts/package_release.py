"""Build a source-only handoff. Use an explicit allowlist to exclude photos and secrets."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ["configs/requirements", "configs/checksums", "contracts", "docs", "infra", "scripts",
               "src/agm_tagger", "tests", "tools"]
FILES = ["README.md", "pyproject.toml", "Makefile", "Dockerfile", "compose.yaml",
         ".dockerignore", ".env.example", "start-local.cmd", "constraints.txt",
         "configs/models.yaml", "configs/probe_features.example.json",
         "configs/cloud_probes.weights.json", "configs/prompts/qwen35-coldstart.yaml"]
EXTENSIONS = {".py", ".yaml", ".json", ".md", ".html", ".sh", ".sql", ".Dockerfile", ".txt"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new handoff ZIP at this path")
    destination = parser.parse_args().output
    packaged = [ROOT / name for name in FILES]
    for directory in DIRECTORIES:
        packaged.extend(p for p in (ROOT / directory).rglob("*") if p.is_file()
                        and p.suffix in EXTENSIONS and "__pycache__" not in p.parts
                        and not p.name.endswith(".new.json"))
    target = destination or ROOT / "dist/agm-tagger.zip"
    output = target.resolve().parent
    output.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output, delete=False, suffix=".part") as tmp:
        staged = Path(tmp.name)
    try:
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(packaged):
                info = zipfile.ZipInfo("agm-tagger/" + path.relative_to(ROOT).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
                archive.writestr(info, path.read_bytes())
        if destination:
            # A new named handoff must never replace a previous release.
            import os
            os.link(staged, target)
        else:
            staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    print(f"{target.name}  SHA-256 {sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()

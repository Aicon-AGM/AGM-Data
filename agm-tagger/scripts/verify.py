"""Run milestone gates in order; an unavailable acceptance suite is a failed gate."""
import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "m2": ("l1_physics_benchmark",),
    "m3": ("golden_probe_regression",),
    "m4": ("workbench_chaos", "split_snapshot"),
    "m5": ("frontend_e2e", "full_stack_load"),
}


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def audit():
    # Keep the terms out of the project itself while checking all shipped text.
    prohibited = ["tenant" + "_id", "license" + "_tier", "RB" + "AC", "Brand" + " Code", "model" + "_release"]
    ignored = {".venv", ".git", ".pytest_cache", "imports", "state", "__pycache__", "build", "dist", "node_modules"}
    suffixes = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".html", ".toml", ".sql", ".sh"}
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(p in ignored or p.endswith(".egg-info") for p in rel.parts):
            continue
        if path.suffix not in suffixes or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8-sig")
        if any(word in content for word in prohibited):
            raise SystemExit(f"Out-of-scope schema name in {rel}")
        if rel.parts[0] == "src" and path.suffix == ".py":
            tokens = r"\b(?:TO" + r"DO|FIX" + r"ME|NotImplemented" + r"Error|mo" + r"ck|fa" + r"ke)\b"
            if re.search(tokens, content, re.I) or any(isinstance(n, ast.Pass) for n in ast.walk(ast.parse(content))):
                raise SystemExit(f"Unimplemented path in {rel}")
    print("Static source audit: OK", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["m1", *SUITES, "all"])
    stage = cli.parse_args().stage
    stages = ["m1", *SUITES] if stage == "all" else [stage]
    for milestone in stages:
        if milestone == "m1":
            audit()
            run("scripts/contracts.py")
            run("-m", "pytest", "tests/unit", "tests/extended", "tests/cpu_probes", "-q",
                "--cov=agm_tagger", "--cov-report=term", "--cov-fail-under=80")
        else:
            folders = [ROOT / "tests" / item for item in SUITES[milestone]]
            missing = [d.name for d in folders if not d.exists() or not any(d.rglob("test_*.py"))]
            if missing:
                raise SystemExit(f"{milestone}: NOT QUALIFIED. Required acceptance suites absent: {', '.join(missing)}")
            run("-m", "pytest", "-q", *map(str, folders))


if __name__ == "__main__":
    main()

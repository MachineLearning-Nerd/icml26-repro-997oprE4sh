"""Hash every public checkout artifact except generated gate copies."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_FILES = {
    "outputs/publication_gate.json",
    "outputs/artifact_manifest.json",
}
EXCLUDED_PARTS = {".git", ".venv", ".pytest_cache", "__pycache__"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files() -> list[Path]:
    return sorted(
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.relative_to(ROOT).as_posix() not in EXCLUDED_FILES
        and not any(part in EXCLUDED_PARTS for part in path.relative_to(ROOT).parts)
    )


def build() -> dict:
    return {
        "version": 1,
        "files": [
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files()
        ],
    }


def main() -> None:
    manifest_path = ROOT / "outputs/artifact_manifest.json"
    manifest_path.write_text(json.dumps(build(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(json.loads(manifest_path.read_text())["files"]), "sha256": sha256(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()

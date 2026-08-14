"""Build the deterministic public evidence bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def selected_paths() -> list[Path]:
    paths = [
        ROOT / "README.md",
        ROOT / "STATUS.md",
        ROOT / "sources.json",
        ROOT / "pyproject.toml",
        ROOT / "repro/requirements.lock.txt",
        ROOT / "repro/configs/jury_claims.json",
        ROOT / "repro/configs/source_contract.json",
        ROOT / "docs/CLAIM_EVIDENCE.md",
        ROOT / "docs/SOURCE_AUDIT.md",
        ROOT / "docs/BRANCH_AUDIT.md",
        ROOT / "docs/PUBLICATION_GATE.md",
        ROOT / "docs/research_log.md",
        ROOT / "docs/primary-v2.pdf",
        ROOT / "source/arxiv-v2/arxiv-2512.15605v2-source.tar",
        ROOT / "source/arxiv-v2/main.tex",
        ROOT / "outputs/source_audit.json",
        ROOT / "outputs/full_results.json",
        ROOT / "outputs/independent_verification.json",
    ]
    paths += sorted((ROOT / "repro/src").glob("*.py"))
    paths += sorted((ROOT / "repro/tests").glob("test_*.py"))
    return paths


def build() -> tuple[int, int, str]:
    paths = selected_paths()
    missing = [path.relative_to(ROOT).as_posix() for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError(f"bundle inputs missing: {missing}")

    records = []
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        record = {
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "encoding": "json" if path.suffix == ".json" else "binary",
        }
        if path.suffix == ".json":
            record["payload"] = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)

    bundle = ROOT / "outputs/evidence_bundle.jsonl"
    temporary = bundle.with_suffix(bundle.suffix + ".tmp")
    temporary.write_text(
        "\n".join(json.dumps(record, sort_keys=True, separators=(",", ":")) for record in records)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(bundle)
    return len(records), bundle.stat().st_size, sha256(bundle)


def main() -> None:
    records, bytes_written, digest = build()
    print(json.dumps({"records": records, "bytes": bytes_written, "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()

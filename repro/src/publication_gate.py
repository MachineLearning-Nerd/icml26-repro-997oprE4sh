"""Run and validate the complete public evidence gate."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PAPER = "997oprE4sh"
ARXIV = "2512.15605v2"
GATE_OUTPUT = ROOT / "outputs/publication_gate.json"
REQUIRED_DOCUMENTS = {
    "README.md",
    "STATUS.md",
    "sources.json",
    "docs/CLAIM_EVIDENCE.md",
    "docs/SOURCE_AUDIT.md",
    "docs/BRANCH_AUDIT.md",
    "docs/PUBLICATION_GATE.md",
    "docs/research_log.md",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run(command: list[str]) -> None:
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(
            f"command failed: {' '.join(command)}\n{completed.stdout}\n{completed.stderr}"
        )
    if completed.stdout:
        print(completed.stdout, end="")


def refresh_live_claims() -> dict[str, str]:
    contract = load_json(ROOT / "repro/configs/jury_claims.json")
    with urllib.request.urlopen(contract["anchored_source"], timeout=30) as response:
        anchored = json.load(response)
    with urllib.request.urlopen(contract["fallback_source"], timeout=30) as response:
        fallback = json.load(response)
    texts = [entry["text"] for entry in anchored[PAPER]]
    require(texts == contract["claims"], "live anchored claim wording or count changed")
    require(len(texts) == 5 and len(fallback[PAPER]) >= 3, "unexpected live claim scope")
    return {
        "anchored": contract["anchored_source"],
        "fallback": contract["fallback_source"],
    }


def verify_source_output() -> dict[str, Any]:
    metadata = load_json(ROOT / "sources.json")
    contract = load_json(ROOT / "repro/configs/source_contract.json")
    source = load_json(ROOT / "outputs/source_audit.json")
    require(metadata["paper"]["arxiv_id"] == "2512.15605", "paper metadata mismatch")
    require(metadata["paper"]["pinned_version"] == "v2", "pinned paper version mismatch")
    require(contract["arxiv_id"] == ARXIV, "source contract version mismatch")
    require(source["source_tar_hash_verified"], "source archive hash failed")
    require(source["primary_tex_hash_verified"], "archive TeX hash failed")
    require(source["primary_tex_file_hash_verified"], "checked-in TeX hash failed")
    require(source["primary_pdf_hash_verified"], "PDF hash failed")
    require(source["all_anchors_present"], "paper anchor audit failed")

    for artifact in metadata["paper_artifacts"].values():
        path = ROOT / artifact["local_path"]
        require(path.is_file(), f"missing paper artifact: {artifact['local_path']}")
        require(path.stat().st_size == artifact["bytes"], f"artifact size failed: {path}")
        require(sha256(path) == artifact["sha256"], f"artifact hash failed: {path}")

    archive = ROOT / metadata["paper_artifacts"]["source_archive"]["local_path"]
    with tarfile.open(archive, "r:*") as handle:
        members = handle.getnames()
        member = handle.extractfile(contract["primary_tex_member"])
        require(member is not None, "main.tex is missing from the source archive")
        require(sha256_bytes(member.read()) == contract["primary_tex_sha256"], "archive TeX hash failed")
    require(len(members) == 17, "source archive member count changed")
    return {
        "paper": metadata["paper"],
        "archive_members": len(members),
        "artifacts": metadata["paper_artifacts"],
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_outputs() -> dict[str, Any]:
    from repro.src import independent_verify

    results = load_json(ROOT / "outputs/full_results.json")
    independent = load_json(ROOT / "outputs/independent_verification.json")
    structural = independent_verify.validate_result(results)
    direct = independent_verify.verify_independent_examples()
    require(structural["counts_pass"], "output grid counts failed")
    require(structural["unique_bijection_grid"], "bijection grid is not unique")
    require(structural["unique_kl_grid"], "KL grid is not unique")
    require(structural["raw_thresholds_pass"], "numeric thresholds failed")
    require(structural["horizon_control_pass"], "horizon control failed")
    require(structural["cost_scope_disclosed"], "complexity scope is not disclosed")
    require(direct["passed"], "independent direct verifier failed")
    require(independent["all_five_claims_independently_verified"], "saved independent verdict failed")
    require(results["all_claims_passed"] and results["all_controls_passed"], "saved claim verdict failed")
    return {
        "claim_count": 5,
        "possible_points": 10,
        "verified_claims": 5,
        "structural": structural,
        "independent_direct_enumeration": direct,
    }


def validate_artifact_bundle(bundle: Path, expected_paths: tuple[Path, ...]) -> str:
    records = [json.loads(line) for line in bundle.read_text(encoding="utf-8").splitlines() if line.strip()]
    require([record["path"] for record in records] == [str(path) for path in expected_paths], "bundle path order failed")
    for record in records:
        path = Path(record["path"])
        raw = path.read_bytes()
        require(path.stat().st_size == record["bytes"], f"bundle size failed: {path}")
        require(sha256(path) == record["sha256"], f"bundle hash failed: {path}")
        if record["encoding"] == "json":
            require(load_json(path) == record["payload"], f"bundle payload failed: {path}")
    return sha256(bundle)


def validate_bundle() -> dict[str, Any]:
    from repro.src.build_bundle import selected_paths

    bundle = ROOT / "outputs/evidence_bundle.jsonl"
    require(bundle.is_file(), "evidence bundle missing")
    expected = tuple(path.relative_to(ROOT).as_posix() for path in selected_paths())
    records = [json.loads(line) for line in bundle.read_text(encoding="utf-8").splitlines() if line.strip()]
    require([record["path"] for record in records] == list(expected), "bundle path order failed")
    for record in records:
        path = ROOT / record["path"]
        require(path.is_file(), f"bundle path missing: {record['path']}")
        require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], f"bundle hash failed: {path}")
        if record["encoding"] == "json":
            require(load_json(path) == record["payload"], f"bundle payload failed: {path}")
    return {"records": len(records), "bytes": bundle.stat().st_size, "sha256": sha256(bundle)}


def validate_manifest() -> dict[str, Any]:
    manifest_path = ROOT / "outputs/artifact_manifest.json"
    manifest = load_json(manifest_path)
    seen = set()
    for record in manifest["files"]:
        require(record["path"] not in seen, f"duplicate manifest path: {record['path']}")
        seen.add(record["path"])
        path = ROOT / record["path"]
        require(path.is_file(), f"manifest path missing: {record['path']}")
        require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], f"manifest hash failed: {path}")
    required = {
        "README.md",
        "STATUS.md",
        "sources.json",
        "docs/primary-v2.pdf",
        "source/arxiv-v2/arxiv-2512.15605v2-source.tar",
        "outputs/full_results.json",
        "outputs/evidence_bundle.jsonl",
    }
    require(required <= seen, "manifest required artifact missing")
    require(not any(path.startswith(".trackio/") or path.startswith("inputs/") or path.startswith("upstream/") for path in seen), "legacy path in manifest")
    return {"files": len(seen), "sha256": sha256(manifest_path)}


def documentation_check() -> dict[str, Any]:
    missing = [relative for relative in REQUIRED_DOCUMENTS if not (ROOT / relative).is_file()]
    require(not missing, f"documentation missing: {missing}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in ("C1", "C2", "C3", "C4", "C5", "Citation", "Thank you", "claim-to-evidence", "Branches"):
        require(marker in readme, f"README marker missing: {marker}")
    return {"required_documents": len(REQUIRED_DOCUMENTS), "passed": True}


def hygiene() -> dict[str, Any]:
    secret = re.compile(r"(?i)(hf_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|BEGIN (?:OPENSSH )?PRIVATE KEY)")
    forbidden = ("DineshAI/", "jinjaladinesh@gmail.com", "/Users/", "/home/")
    suffixes = {".py", ".sh", ".json", ".jsonl", ".md", ".txt", ".toml", ".yaml", ".yml"}
    skipped = {"repro/src/publication_gate.py", "outputs/evidence_bundle.jsonl"}
    bad = []
    scanned = 0
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if (
            not path.is_file()
            or relative in skipped
            or path.suffix not in suffixes
            or any(part in {".git", ".venv", ".pytest_cache", "__pycache__"} for part in path.relative_to(ROOT).parts)
        ):
            continue
        text = path.read_text(errors="replace")
        if secret.search(text) or any(fragment.lower() in text.lower() for fragment in forbidden):
            bad.append(relative)
        scanned += 1

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, text=True, capture_output=True, check=True).stdout.splitlines()
    require(not (ROOT / ".trackio").exists(), "Trackio state remains")
    require(not (ROOT / "inputs").exists() and not any(path.startswith("inputs/") for path in tracked), "legacy inputs directory remains")
    require(not (ROOT / "upstream").exists(), "upstream checkout remains")
    require(not bad, f"hygiene findings: {bad}")
    return {"passed": True, "scanned_text_files": scanned, "tracked_files": len(tracked)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-producers", action="store_true", help="validate saved outputs without rerunning finite producers")
    args = parser.parse_args()

    claims_source = refresh_live_claims()
    run([sys.executable, "-m", "repro.src.source_audit", "--output", "outputs/source_audit.json"])
    if not args.skip_producers:
        run([sys.executable, "-m", "repro.src.reproduce", "--output", "outputs/full_results.json"])
    run([sys.executable, "-m", "repro.src.independent_verify", "--results", "outputs/full_results.json", "--output", "outputs/independent_verification.json"])
    run([sys.executable, "-m", "unittest", "discover", "-s", "repro/tests", "-v"])

    source = verify_source_output()
    results = validate_outputs()
    if not args.skip_producers:
        run([sys.executable, "-m", "repro.src.build_bundle"])
    bundle = validate_bundle()
    run([sys.executable, "-m", "repro.src.artifact_manifest"])
    manifest = validate_manifest()
    docs = documentation_check()
    clean = hygiene()

    gate = {
        "gate_version": "publication-v1",
        "paper": PAPER,
        "arxiv": ARXIV,
        "status": "SCOPED_PASS",
        "overall_status": "VERIFIED_SCOPED_ALL_FIVE_CLAIMS",
        "strict_status": "NOT_READY",
        "publication_gate_passed": True,
        "claim_count": results["claim_count"],
        "possible_points": results["possible_points"],
        "verified_claims": results["verified_claims"],
        "claims_source_urls": claims_source,
        "source": source,
        "results": results,
        "evidence_bundle": bundle,
        "artifact_manifest": manifest,
        "tests_passed": True,
        "documentation_check_passed": docs["passed"],
        "hygiene": clean,
        "limitations": [
            "The audit is pinned to arXiv v2 because the challenge source contract is version-specific.",
            "The numerical checks are exact finite function-space checks, not a rerun of every Transformer experiment.",
            "The conversion-cost result is scoped to an arbitrary non-merging prefix tree and a local sequence query.",
            "No competition score or author endorsement is claimed.",
        ],
    }
    GATE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    GATE_OUTPUT.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(gate, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

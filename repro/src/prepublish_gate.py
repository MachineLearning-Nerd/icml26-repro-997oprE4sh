#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

PAPER = "997oprE4sh"
BUNDLE = Path("outputs/997oprE4sh_full_evidence_bundle.jsonl")
ARTIFACTS = (
    Path("outputs/source_audit.json"),
    Path("outputs/full_results.json"),
    Path("outputs/independent_verification.json"),
    Path("repro/configs/jury_claims.json"),
    Path("repro/configs/source_contract.json"),
    Path("inputs/arxiv-2512.15605v2-source.tar"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(command):
    shown = ["python" if index == 0 else value for index, value in enumerate(command)]
    print("$ " + " ".join(shown), flush=True)
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    print(completed.stdout, end="", flush=True)
    completed.check_returncode()


def refresh_live_claims():
    contract = json.loads(Path("repro/configs/jury_claims.json").read_text())
    with urllib.request.urlopen(contract["anchored_source"], timeout=30) as response:
        anchored = json.load(response)
    with urllib.request.urlopen(contract["fallback_source"], timeout=30) as response:
        fallback = json.load(response)
    texts = [entry["text"] for entry in anchored[PAPER]]
    if texts != contract["claims"]:
        raise RuntimeError("live anchored claim count or wording drifted")
    if len(fallback[PAPER]) < 3:
        raise RuntimeError("fallback claim record unexpectedly incomplete")
    return {"anchored": contract["anchored_source"], "fallback": contract["fallback_source"]}, len(texts)


def hygiene_gate():
    absolute_hits, secret_hits, env_files = [], [], []
    secret_pattern = re.compile(r"(?i)(hf_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|api[_-]?key\s*[:=]\s*['\"][^'\"]+)")
    suffixes = {".py", ".sh", ".json", ".md", ".txt", ".toml", ".yaml", ".yml"}
    scanned = 0
    for path in Path(".").rglob("*"):
        if not path.is_file() or any(part in {".git", ".venv", "__pycache__"} for part in path.parts):
            continue
        relative = path.as_posix().removeprefix("./")
        if relative == ".trackio/metadata.json" or relative.endswith((".sync.log", ".sync_lock")):
            continue
        if path.name == ".env" or path.name.startswith(".env."):
            env_files.append(relative)
        if path.suffix.lower() not in suffixes:
            continue
        scanned += 1
        text = path.read_text(errors="replace")
        local_prefix = "/" + "home" + "/dineshai/"
        if local_prefix in text:
            absolute_hits.append(relative)
        if secret_pattern.search(text):
            secret_hits.append(relative)
    result = {"text_files_scanned": scanned, "absolute_path_hits": absolute_hits, "secret_hits": secret_hits, "env_files": env_files}
    if absolute_hits or secret_hits or env_files:
        raise RuntimeError(json.dumps(result, sort_keys=True))
    return result


def write_bundle(paths=ARTIFACTS):
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for path in paths:
        raw = path.read_bytes()
        try:
            payload = json.loads(raw)
            encoding = "json"
        except (json.JSONDecodeError, UnicodeDecodeError):
            payload = base64.b64encode(raw).decode("ascii")
            encoding = "base64"
        records.append({"path": path.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw), "encoding": encoding, "payload": payload})
    with BUNDLE.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    return sha256(BUNDLE)


def validate_artifact_bundle(bundle, expected_paths):
    path = Path(bundle)
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    if [record["path"] for record in records] != [str(item) for item in expected_paths]:
        raise RuntimeError("bundle path order mismatch")
    for record in records:
        source = Path(record["path"])
        raw = source.read_bytes()
        if len(raw) != record["size"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise RuntimeError(f"bundle source mismatch: {source}")
        decoded = json.dumps(record["payload"], sort_keys=True) if record["encoding"] == "json" else base64.b64decode(record["payload"])
        if record["encoding"] == "base64" and decoded != raw:
            raise RuntimeError(f"bundle payload mismatch: {source}")
        if record["encoding"] == "json" and record["payload"] != json.loads(raw):
            raise RuntimeError(f"bundle JSON payload mismatch: {source}")
    return sha256(path)


def validate_required_local_artifact(metadata, required):
    matches = [entry for entry in metadata.get("local_path_artifacts", []) if entry.get("path") == required]
    if len(matches) != 1:
        raise RuntimeError("required Trackio artifact is not registered exactly once")
    entry = matches[0]
    path = Path(required).resolve()
    if Path(entry.get("abs_path", "")).resolve() != path or entry.get("artifact_type") != "dataset" or entry.get("size") != path.stat().st_size:
        raise RuntimeError("registered Trackio artifact metadata mismatch")
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources, claim_count = refresh_live_claims()
    commands = [
        [sys.executable, "repro/src/source_audit.py", "--output", "outputs/source_audit.json"],
        [sys.executable, "repro/src/reproduce.py", "--output", "outputs/full_results.json"],
        [sys.executable, "repro/src/independent_verify.py", "--results", "outputs/full_results.json", "--output", "outputs/independent_verification.json"],
        [sys.executable, "-m", "unittest", "discover", "-s", "repro/tests", "-v"],
    ]
    for command in commands:
        run(command)
    source = json.loads(Path("outputs/source_audit.json").read_text())
    results = json.loads(Path("outputs/full_results.json").read_text())
    independent = json.loads(Path("outputs/independent_verification.json").read_text())
    if not all((source["source_tar_hash_verified"], source["primary_tex_hash_verified"], source["all_anchors_present"], results["all_claims_passed"], results["all_controls_passed"], independent["all_five_claims_independently_verified"])):
        raise RuntimeError("claim evidence did not pass")
    conclusion = Path(".trackio/logbook/pages/conclusion/page.md")
    if not conclusion.is_file() or f"FULL_GATE_READY: {PAPER}" not in conclusion.read_text():
        raise RuntimeError("final Trackio conclusion marker missing")
    hygiene = hygiene_gate()
    bundle_hash = write_bundle()
    if validate_artifact_bundle(BUNDLE, ARTIFACTS) != bundle_hash:
        raise RuntimeError("bundle hash changed during validation")
    gate = {
        "paper": PAPER,
        "claims": claim_count,
        "maximum_points": 2 * claim_count,
        "claims_source_urls": sources,
        "live_claims_verified": claim_count,
        "tests_passed": True,
        "publication_gate_passed": True,
        "artifact_paths": [path.as_posix() for path in ARTIFACTS],
        "artifact_sha256": {path.as_posix(): sha256(path) for path in ARTIFACTS},
        "trackio_artifact_bundle": BUNDLE.as_posix(),
        "trackio_artifact_bundle_sha256": bundle_hash,
        "hygiene": hygiene,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
    print(json.dumps(gate, sort_keys=True))


if __name__ == "__main__":
    main()

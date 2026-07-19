# Conclusion


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_b26a9bc8d767", "created_at": "2026-07-19T19:20:13+00:00", "title": "Historical gate state"}
-->
Initial scaffold note: publication remains prohibited until a later pinned evidence-derived cell contains `FULL_GATE_READY: 997oprE4sh` and the wrapped final gate exits zero.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_ca90032f19b1", "created_at": "2026-07-19T19:21:08+00:00", "title": "Executive summary", "pinned": true, "pinned_at": "2026-07-19T19:21:08+00:00"}
-->
**Outcome: all five live anchored jury claims are reproduced.** Exact finite function-space enumeration verifies the ARM-EBM bijection, its soft-Bellman fixed point, equality of NLL minima, the sequence KL bound, and the stated conversion-cost separation. A separately implemented direct path enumerator agrees, all destructive controls fail as intended, and the source archive/TeX hashes and claim wording are pinned.

## Scope & cost

| Item | This reproduction | Full claim scope |
| --- | --- | --- |
| Bijection / Bellman | 300 complete random response trees; 49,560 sequence cells | Exact finite function space |
| NLL / KL | 60 target distributions; 1,200 perturbations | Exact distributions, no sampling proxy |
| Complexity | 35 exact `(V,T)` cells through V=T=8 | Arbitrary non-merging prefix tree |
| Hardware | Local CPU, 4 cores | CPU sufficient |
| Time / external cost | Under one minute per complete run / $0 | No cloud compute |
| Outcome | 5/5 claims verified; 10 possible points | Full anchored contract |

The complexity result is not overgeneralized to structured merged-state lattices.

FULL_GATE_READY: 997oprE4sh


---
<!-- trackio-cell
{"type": "code", "id": "cell_50e7bca8c350", "created_at": "2026-07-19T19:24:57+00:00", "title": "Fail-closed five-claim publication gate", "command": ["python", "repro/src/prepublish_gate.py", "--output", "outputs/prepublish_gate.json"], "exit_code": 0, "duration_s": 23.709}
-->
````bash
$ python repro/src/prepublish_gate.py --output outputs/prepublish_gate.json
````

exit 0 · 23.7s


````python title=prepublish_gate.py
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

````


````json title=prepublish_gate.json
{
  "artifact_paths": [
    "outputs/source_audit.json",
    "outputs/full_results.json",
    "outputs/independent_verification.json",
    "repro/configs/jury_claims.json",
    "repro/configs/source_contract.json",
    "inputs/arxiv-2512.15605v2-source.tar"
  ],
  "artifact_sha256": {
    "inputs/arxiv-2512.15605v2-source.tar": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d",
    "outputs/full_results.json": "507274628652ecaf74ee1479f99a31ad086c31a275fdc3bc11f03d66fa774891",
    "outputs/independent_verification.json": "97627a6628c8e7bc213085ca6558c96138d5610dd2401495baffa96d86f2badd",
    "outputs/source_audit.json": "c9325f225327738ca9c7ac235aa250de7ed428e16ddb86280e5b9340c627db74",
    "repro/configs/jury_claims.json": "a149c7db3b75cb0f72c587127c3d07f51e1815d17286d5e20c1547bf7fb08a0e",
    "repro/configs/source_contract.json": "f0eb4c27cb3b9dfb65c1e6160fc537978a21445e4aba8778ace87e6cd9a86d79"
  },
  "claims": 5,
  "claims_source_urls": {
    "anchored": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims_anchored.json",
    "fallback": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims.json"
  },
  "hygiene": {
    "absolute_path_hits": [],
    "env_files": [],
    "secret_hits": [],
    "text_files_scanned": 25
  },
  "live_claims_verified": 5,
  "maximum_points": 10,
  "paper": "997oprE4sh",
  "publication_gate_passed": true,
  "tests_passed": true,
  "trackio_artifact_bundle": "outputs/997oprE4sh_full_evidence_bundle.jsonl",
  "trackio_artifact_bundle_sha256": "5c6b9d5bfcf71aab4ad2f3eac3d046b1fdf448140117123981f86a51cc71fda3"
}

````


````output
$ python repro/src/source_audit.py --output outputs/source_audit.json
{"all_anchors_present": true, "anchor_counts": {"The cost of converting an ARM to an EBM is $O(VT)$": 1, "\\KL(p^\\ebm_{\\Rsub{r}}(\\cdot|\\x), p^\\arm_q(\\cdot|\\x))": 3, "\\begin{proposition}[Bijection in function space]\\label{prop:bijection}": 1, "\\begin{proposition}[Equivalence of minima]\\label{prop:same_minima}": 1, "\\le 2T \\max_{\\substack{\\s \\in \\cS(\\x)\\\\ y \\in \\augvoc}} |q^\\star(\\s, y) - q(\\s, y)|": 1, "p^\\ebm_{\\Rsub{r}}(\\y | \\x) &= p^\\arm_q(\\y | \\x)": 1, "q(\\s, a) = r(\\s, a) + \\gamma \\EE_{S \\sim \\mu(\\cdot | \\s, a)} V_{q}(S)": 1, "the cost of converting an EBM into an ARM is $O(V^T)$": 1}, "arxiv_id": "2512.15605v2", "primary_tex_hash_verified": true, "primary_tex_sha256": "5f0c44df3f610d0ca6d688e5a78d3d4a0f193f78189c2d9d5d6c62b8203733ad", "source_tar_hash_verified": true, "source_tar_sha256": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d"}
$ python repro/src/reproduce.py --output outputs/full_results.json
{"all_claims_passed": true, "all_controls_passed": true, "summary": {"claim_1": {"cells": 300, "max_inverse_error": 8.881784197001252e-16, "max_probability_error": 7.771561172376096e-16, "max_roundtrip_error": 8.881784197001252e-16, "passed": true, "sequence_probability_cells": 49560}, "claim_2": {"cells": 300, "max_fixed_point_error": 0.0, "max_sweeps": 6, "passed": true}, "claim_3": {"cells": 60, "max_minimum_gap": 1.7763568394002505e-15, "minimum_random_control_excess": 0.07935384831711811, "minimum_uniform_control_excess": 0.11240717465961958, "passed": true, "sequence_cells": 3430}, "claim_4": {"cells": 1200, "maximum_kl_to_bound_ratio": 0.08868681514684223, "passed": true, "violations": 0}, "claim_5": {"cells": 35, "largest_separation_ratio": 262144.0, "passed": true}, "controls": {"cells": 300, "omit_lookahead_detected": 300, "passed": true, "wrong_inverse_sign_detected": 300}}}
$ python repro/src/independent_verify.py --results outputs/full_results.json --output outputs/independent_verification.json
{"all_five_claims_independently_verified": true, "independent_direct_enumeration": {"examples": 12, "max_bellman_error": 4.440892098500626e-16, "max_inverse_error": 4.440892098500626e-16, "max_kl_violation": -0.7686673204527795, "max_nll_gap": 0.0, "max_probability_error": 1.1102230246251565e-16, "passed": true}, "paper": "997oprE4sh", "structural": {"cost_scope_disclosed": true, "counts_pass": true, "exact_counts": {"bellman_rows": 300, "bijection_rows": 300, "conversion_cost_rows": 35, "destructive_control_rows": 300, "kl_rows": 1200, "nll_rows": 60}, "expected_counts": {"bellman_rows": 300, "bijection_rows": 300, "conversion_cost_rows": 35, "destructive_control_rows": 300, "kl_rows": 1200, "nll_rows": 60}, "horizon_control_pass": true, "raw_thresholds_pass": true, "unique_bijection_grid": true, "unique_kl_grid": true}}
$ python -m unittest discover -s repro/tests -v
test_bundle_roundtrip_and_source_mutation_rejection (test_reproduction.ReproductionTests.test_bundle_roundtrip_and_source_mutation_rejection) ... ok
test_cost_claim_is_scoped_and_exact (test_reproduction.ReproductionTests.test_cost_claim_is_scoped_and_exact) ... ok
test_destructive_controls_are_detected_everywhere (test_reproduction.ReproductionTests.test_destructive_controls_are_detected_everywhere) ... ok
test_exact_full_grids_and_all_claims_pass (test_reproduction.ReproductionTests.test_exact_full_grids_and_all_claims_pass) ... ok
test_independent_direct_enumerator_passes (test_reproduction.ReproductionTests.test_independent_direct_enumerator_passes) ... ok
test_live_contract_has_five_exact_claims (test_reproduction.ReproductionTests.test_live_contract_has_five_exact_claims) ... ok
test_missing_or_duplicate_grid_cell_is_rejected (test_reproduction.ReproductionTests.test_missing_or_duplicate_grid_cell_is_rejected) ... ok
test_publisher_is_github_first_then_atomic_queue (test_reproduction.ReproductionTests.test_publisher_is_github_first_then_atomic_queue) ... ok
test_target_construction_reproduces_distribution (test_reproduction.ReproductionTests.test_target_construction_reproduces_distribution) ... ok

----------------------------------------------------------------------
Ran 9 tests in 0.021s

OK
{"artifact_paths": ["outputs/source_audit.json", "outputs/full_results.json", "outputs/independent_verification.json", "repro/configs/jury_claims.json", "repro/configs/source_contract.json", "inputs/arxiv-2512.15605v2-source.tar"], "artifact_sha256": {"inputs/arxiv-2512.15605v2-source.tar": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d", "outputs/full_results.json": "507274628652ecaf74ee1479f99a31ad086c31a275fdc3bc11f03d66fa774891", "outputs/independent_verification.json": "97627a6628c8e7bc213085ca6558c96138d5610dd2401495baffa96d86f2badd", "outputs/source_audit.json": "c9325f225327738ca9c7ac235aa250de7ed428e16ddb86280e5b9340c627db74", "repro/configs/jury_claims.json": "a149c7db3b75cb0f72c587127c3d07f51e1815d17286d5e20c1547bf7fb08a0e", "repro/configs/source_contract.json": "f0eb4c27cb3b9dfb65c1e6160fc537978a21445e4aba8778ace87e6cd9a86d79"}, "claims": 5, "claims_source_urls": {"anchored": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims_anchored.json", "fallback": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims.json"}, "hygiene": {"absolute_path_hits": [], "env_files": [], "secret_hits": [], "text_files_scanned": 25}, "live_claims_verified": 5, "maximum_points": 10, "paper": "997oprE4sh", "publication_gate_passed": true, "tests_passed": true, "trackio_artifact_bundle": "outputs/997oprE4sh_full_evidence_bundle.jsonl", "trackio_artifact_bundle_sha256": "5c6b9d5bfcf71aab4ad2f3eac3d046b1fdf448140117123981f86a51cc71fda3"}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_8b3ab45d9902", "created_at": "2026-07-19T19:24:57+00:00", "title": "Artifact: 997oprE4sh_full_evidence_bundle.jsonl", "path": "outputs/997oprE4sh_full_evidence_bundle.jsonl", "size": 1723403, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/997oprE4sh_full_evidence_bundle.jsonl` · dataset · 1.7 MB

https://huggingface.co/buckets/DineshAI/997oprE4sh-artifacts#logbook-files/outputs/997oprE4sh_full_evidence_bundle.jsonl


---
<!-- trackio-cell
{"type": "code", "id": "cell_cb7d0efe7f9c", "created_at": "2026-07-19T19:26:17+00:00", "title": "Refresh gate after whitespace hygiene", "command": ["python", "repro/src/prepublish_gate.py", "--output", "outputs/prepublish_gate.json"], "exit_code": 0, "duration_s": 24.756}
-->
````bash
$ python repro/src/prepublish_gate.py --output outputs/prepublish_gate.json
````

exit 0 · 24.8s


````python title=prepublish_gate.py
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

````


````json title=prepublish_gate.json
{
  "artifact_paths": [
    "outputs/source_audit.json",
    "outputs/full_results.json",
    "outputs/independent_verification.json",
    "repro/configs/jury_claims.json",
    "repro/configs/source_contract.json",
    "inputs/arxiv-2512.15605v2-source.tar"
  ],
  "artifact_sha256": {
    "inputs/arxiv-2512.15605v2-source.tar": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d",
    "outputs/full_results.json": "aac34f4dd0bbed7acba058cd7d0c9527188929892eed84d4b8efecb076d3b689",
    "outputs/independent_verification.json": "97627a6628c8e7bc213085ca6558c96138d5610dd2401495baffa96d86f2badd",
    "outputs/source_audit.json": "c9325f225327738ca9c7ac235aa250de7ed428e16ddb86280e5b9340c627db74",
    "repro/configs/jury_claims.json": "1a3d5d9bb2b6b63b60cf9de935d027ea5377dd9e2645f434280549b221611db2",
    "repro/configs/source_contract.json": "2b4456daefc0330aa815831427cb41a48f32ba964baaad77252889eb38a2227e"
  },
  "claims": 5,
  "claims_source_urls": {
    "anchored": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims_anchored.json",
    "fallback": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims.json"
  },
  "hygiene": {
    "absolute_path_hits": [],
    "env_files": [],
    "secret_hits": [],
    "text_files_scanned": 25
  },
  "live_claims_verified": 5,
  "maximum_points": 10,
  "paper": "997oprE4sh",
  "publication_gate_passed": true,
  "tests_passed": true,
  "trackio_artifact_bundle": "outputs/997oprE4sh_full_evidence_bundle.jsonl",
  "trackio_artifact_bundle_sha256": "18b78b9578b8771bffa3ddb32ad96b4d9b4b2b2e19ba8080d5cb1f9006af678c"
}

````


````output
$ python repro/src/source_audit.py --output outputs/source_audit.json
{"all_anchors_present": true, "anchor_counts": {"The cost of converting an ARM to an EBM is $O(VT)$": 1, "\\KL(p^\\ebm_{\\Rsub{r}}(\\cdot|\\x), p^\\arm_q(\\cdot|\\x))": 3, "\\begin{proposition}[Bijection in function space]\\label{prop:bijection}": 1, "\\begin{proposition}[Equivalence of minima]\\label{prop:same_minima}": 1, "\\le 2T \\max_{\\substack{\\s \\in \\cS(\\x)\\\\ y \\in \\augvoc}} |q^\\star(\\s, y) - q(\\s, y)|": 1, "p^\\ebm_{\\Rsub{r}}(\\y | \\x) &= p^\\arm_q(\\y | \\x)": 1, "q(\\s, a) = r(\\s, a) + \\gamma \\EE_{S \\sim \\mu(\\cdot | \\s, a)} V_{q}(S)": 1, "the cost of converting an EBM into an ARM is $O(V^T)$": 1}, "arxiv_id": "2512.15605v2", "primary_tex_hash_verified": true, "primary_tex_sha256": "5f0c44df3f610d0ca6d688e5a78d3d4a0f193f78189c2d9d5d6c62b8203733ad", "source_tar_hash_verified": true, "source_tar_sha256": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d"}
$ python repro/src/reproduce.py --output outputs/full_results.json
{"all_claims_passed": true, "all_controls_passed": true, "summary": {"claim_1": {"cells": 300, "max_inverse_error": 8.881784197001252e-16, "max_probability_error": 7.771561172376096e-16, "max_roundtrip_error": 8.881784197001252e-16, "passed": true, "sequence_probability_cells": 49560}, "claim_2": {"cells": 300, "max_fixed_point_error": 0.0, "max_sweeps": 6, "passed": true}, "claim_3": {"cells": 60, "max_minimum_gap": 1.7763568394002505e-15, "minimum_random_control_excess": 0.07935384831711811, "minimum_uniform_control_excess": 0.11240717465961958, "passed": true, "sequence_cells": 3430}, "claim_4": {"cells": 1200, "maximum_kl_to_bound_ratio": 0.08868681514684223, "passed": true, "violations": 0}, "claim_5": {"cells": 35, "largest_separation_ratio": 262144.0, "passed": true}, "controls": {"cells": 300, "omit_lookahead_detected": 300, "passed": true, "wrong_inverse_sign_detected": 300}}}
$ python repro/src/independent_verify.py --results outputs/full_results.json --output outputs/independent_verification.json
{"all_five_claims_independently_verified": true, "independent_direct_enumeration": {"examples": 12, "max_bellman_error": 4.440892098500626e-16, "max_inverse_error": 4.440892098500626e-16, "max_kl_violation": -0.7686673204527795, "max_nll_gap": 0.0, "max_probability_error": 1.1102230246251565e-16, "passed": true}, "paper": "997oprE4sh", "structural": {"cost_scope_disclosed": true, "counts_pass": true, "exact_counts": {"bellman_rows": 300, "bijection_rows": 300, "conversion_cost_rows": 35, "destructive_control_rows": 300, "kl_rows": 1200, "nll_rows": 60}, "expected_counts": {"bellman_rows": 300, "bijection_rows": 300, "conversion_cost_rows": 35, "destructive_control_rows": 300, "kl_rows": 1200, "nll_rows": 60}, "horizon_control_pass": true, "raw_thresholds_pass": true, "unique_bijection_grid": true, "unique_kl_grid": true}}
$ python -m unittest discover -s repro/tests -v
test_bundle_roundtrip_and_source_mutation_rejection (test_reproduction.ReproductionTests.test_bundle_roundtrip_and_source_mutation_rejection) ... ok
test_cost_claim_is_scoped_and_exact (test_reproduction.ReproductionTests.test_cost_claim_is_scoped_and_exact) ... ok
test_destructive_controls_are_detected_everywhere (test_reproduction.ReproductionTests.test_destructive_controls_are_detected_everywhere) ... ok
test_exact_full_grids_and_all_claims_pass (test_reproduction.ReproductionTests.test_exact_full_grids_and_all_claims_pass) ... ok
test_independent_direct_enumerator_passes (test_reproduction.ReproductionTests.test_independent_direct_enumerator_passes) ... ok
test_live_contract_has_five_exact_claims (test_reproduction.ReproductionTests.test_live_contract_has_five_exact_claims) ... ok
test_missing_or_duplicate_grid_cell_is_rejected (test_reproduction.ReproductionTests.test_missing_or_duplicate_grid_cell_is_rejected) ... ok
test_publisher_is_github_first_then_atomic_queue (test_reproduction.ReproductionTests.test_publisher_is_github_first_then_atomic_queue) ... ok
test_target_construction_reproduces_distribution (test_reproduction.ReproductionTests.test_target_construction_reproduces_distribution) ... ok

----------------------------------------------------------------------
Ran 9 tests in 0.020s

OK
{"artifact_paths": ["outputs/source_audit.json", "outputs/full_results.json", "outputs/independent_verification.json", "repro/configs/jury_claims.json", "repro/configs/source_contract.json", "inputs/arxiv-2512.15605v2-source.tar"], "artifact_sha256": {"inputs/arxiv-2512.15605v2-source.tar": "fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d", "outputs/full_results.json": "aac34f4dd0bbed7acba058cd7d0c9527188929892eed84d4b8efecb076d3b689", "outputs/independent_verification.json": "97627a6628c8e7bc213085ca6558c96138d5610dd2401495baffa96d86f2badd", "outputs/source_audit.json": "c9325f225327738ca9c7ac235aa250de7ed428e16ddb86280e5b9340c627db74", "repro/configs/jury_claims.json": "1a3d5d9bb2b6b63b60cf9de935d027ea5377dd9e2645f434280549b221611db2", "repro/configs/source_contract.json": "2b4456daefc0330aa815831427cb41a48f32ba964baaad77252889eb38a2227e"}, "claims": 5, "claims_source_urls": {"anchored": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims_anchored.json", "fallback": "https://huggingface.co/spaces/ICML-2026-agent-repro/challenge/resolve/main/claims.json"}, "hygiene": {"absolute_path_hits": [], "env_files": [], "secret_hits": [], "text_files_scanned": 25}, "live_claims_verified": 5, "maximum_points": 10, "paper": "997oprE4sh", "publication_gate_passed": true, "tests_passed": true, "trackio_artifact_bundle": "outputs/997oprE4sh_full_evidence_bundle.jsonl", "trackio_artifact_bundle_sha256": "18b78b9578b8771bffa3ddb32ad96b4d9b4b2b2e19ba8080d5cb1f9006af678c"}

````


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_0c2f9f49fc5c", "created_at": "2026-07-19T19:26:17+00:00", "title": "Artifact: 997oprE4sh_full_evidence_bundle.jsonl", "path": "outputs/997oprE4sh_full_evidence_bundle.jsonl", "size": 1723403, "artifact_type": "dataset", "auto": true}
-->
**📦 Artifact** `outputs/997oprE4sh_full_evidence_bundle.jsonl` · dataset · 1.7 MB

https://huggingface.co/buckets/DineshAI/997oprE4sh-artifacts#logbook-files/outputs/997oprE4sh_full_evidence_bundle.jsonl

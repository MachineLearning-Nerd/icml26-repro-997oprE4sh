#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
source .venv/bin/activate

paper_id="997oprE4sh"
slug="icml26-repro-997oprE4sh-arm-ebm-equivalence"
hf_space="DineshAI/${paper_id}"
gh_repo="MachineLearning-Nerd/icml26-repro-${paper_id}"
bundle="outputs/${paper_id}_full_evidence_bundle.jsonl"

preflight() {
  hf auth whoami | rg -q 'user=DineshAI'
  gh auth status --hostname github.com >/dev/null
  jq -e --arg paper "$paper_id" '
    .openreview_id == $paper and
    .arxiv_id == "2512.15605v2" and
    (.tags | index("icml2026-repro")) and
    (.tags | index("paper-997oprE4sh"))
  ' .trackio/metadata.json >/dev/null
  rg -Fxq '.trackio/metadata.json' .gitignore
  rg -Fxq 'outputs/997oprE4sh_full_evidence_bundle.jsonl' .gitignore
  printf '%s\n' 'Publication preflight passed (no external writes).'
}

if [[ "${1:-}" == "--preflight" ]]; then
  preflight
  exit 0
fi

preflight
python - <<'PY'
import json
from pathlib import Path
from repro.src.prepublish_gate import hygiene_gate, validate_artifact_bundle, validate_required_local_artifact

gate = json.loads(Path("outputs/prepublish_gate.json").read_text())
assert gate["paper"] == "997oprE4sh"
assert gate["claims"] == 5 and gate["live_claims_verified"] == 5
assert gate["maximum_points"] == 10
assert gate["tests_passed"] is True and gate["publication_gate_passed"] is True
assert validate_artifact_bundle(gate["trackio_artifact_bundle"], tuple(gate["artifact_paths"])) == gate["trackio_artifact_bundle_sha256"]
assert "FULL_GATE_READY: 997oprE4sh" in Path(".trackio/logbook/pages/conclusion/page.md").read_text()
validate_required_local_artifact(json.loads(Path(".trackio/metadata.json").read_text()), gate["trackio_artifact_bundle"])
hygiene_gate()
print("Verified five-claim gate, six bundle records, registered artifact, marker, and hygiene")
PY

git branch -M main
git config user.name "MachineLearning-Nerd"
git config user.email "MachineLearning-Nerd@users.noreply.github.com"
git add -A
git diff --cached --check
local_prefix="/home/${USER}/"
if git grep --cached -n -F "$local_prefix" -- .; then
  printf '%s\n' 'Refusing push: staged files contain a local absolute path.' >&2
  exit 1
fi
if ! git diff --cached --quiet; then
  git commit -m "Reproduce ${paper_id} across all five anchored claims"
fi

remote_url="https://github.com/${gh_repo}.git"
if gh repo view "$gh_repo" --json url >/dev/null 2>&1; then
  if git remote get-url origin >/dev/null 2>&1; then git remote set-url origin "$remote_url"; else git remote add origin "$remote_url"; fi
  git push -u origin main
else
  gh repo create "$gh_repo" --public --source=. --remote=origin --push
fi

python ../../icml-2026-reproduction-challenge/scripts/enqueue_backlog.py \
  --orid "$paper_id" --slug "$slug" --paper-dir . \
  --gate outputs/prepublish_gate.json \
  --marker-file .trackio/logbook/pages/conclusion/page.md

printf 'Queued for the shared HF publisher; waiting for %s ...\n' "$hf_space"
until hf spaces info "$hf_space" --format json >/dev/null 2>&1; do sleep 60; done
space_info="$(hf spaces info "$hf_space" --format json)"
jq -e --arg expected "$hf_space" '
  .id == $expected and .private == false and
  (.sha | type == "string" and length > 0) and
  (.tags | index("icml2026-repro")) and
  (.tags | index("paper-997oprE4sh"))
' <<<"$space_info" >/dev/null

until jq -e '.artifacts_bucket | type == "string" and length > 0' .trackio/metadata.json >/dev/null 2>&1; do sleep 10; done
artifact_bucket="$(jq -er '.artifacts_bucket' .trackio/metadata.json)"
bundle_size="$(stat -c '%s' "$bundle")"
bucket_info="$(hf buckets list "$artifact_bucket" --recursive --format json)"
jq -e --arg path "logbook-files/$bundle" --argjson size "$bundle_size" \
  'any(.[]; .type == "file" and .path == $path and .size == $size)' <<<"$bucket_info" >/dev/null

check_dir="$(mktemp -d)"
trap 'case "$check_dir" in /tmp/*) rm -rf -- "$check_dir" ;; esac' EXIT
hf download "$hf_space" --type space --include 'pages/conclusion/page.md' --local-dir "$check_dir" --quiet >/dev/null
rg -Fq "FULL_GATE_READY: ${paper_id}" "$check_dir/pages/conclusion/page.md"

git add -A
git diff --cached --check
if git grep --cached -n -F "$local_prefix" -- .; then
  printf '%s\n' 'Refusing final push: staged files contain a local absolute path.' >&2
  exit 1
fi
if ! git diff --cached --quiet; then git commit -m 'Record verified Hugging Face publication links'; fi
git push -u origin main

printf 'GitHub: https://github.com/%s @ %s\n' "$gh_repo" "$(git rev-parse HEAD)"
printf 'Space: https://huggingface.co/spaces/%s @ %s\n' "$hf_space" "$(jq -r '.sha' <<<"$space_info")"
printf 'Artifacts: https://huggingface.co/buckets/%s (%s bytes verified)\n' "$artifact_bucket" "$bundle_size"

# Publication gate

The gate is [`repro/src/publication_gate.py`](../repro/src/publication_gate.py).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r repro/requirements.lock.txt
.venv/bin/python -m repro.src.publication_gate
```

It performs these checks in order:

1. Refresh the five live anchored claims and verify their wording matches the
   checked-in contract.
2. Run the source audit, full finite-tree producers, independent verifier, and
   focused unit tests unless `--skip-producers` is supplied.
3. Verify the arXiv v2 archive, extracted and local TeX, PDF, required source
   anchors, exact output grids, numerical thresholds, and controls.
4. Build and validate the deterministic `outputs/evidence_bundle.jsonl` and
   hash the public checkout in `outputs/artifact_manifest.json`.
5. Check the README, status, source, branch, research, and gate documents.
6. Reject Trackio state, legacy `inputs/` or `upstream/` trees, local absolute
   paths, environment files, and obvious credentials.

`--skip-producers` is useful for a quick clean-checkout validation of already
recorded outputs. It still performs the source, result, bundle, manifest,
documentation, and hygiene checks.

The recorded outcome is:

- `SCOPED_PASS`;
- 5/5 claims verified within the five-claim contract;
- 10/10 possible points represented by this audit record; and
- strict paper-wide replication and author endorsement are not claimed.

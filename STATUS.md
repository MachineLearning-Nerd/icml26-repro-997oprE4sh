# Audit status — ARM/EBM function-space equivalence

Updated 2026-08-14 for *Autoregressive Language Models are Secretly
Energy-Based Models: Insights into the Lookahead Capabilities of Next-Token
Prediction*, arXiv `2512.15605v2`, OpenReview `997oprE4sh`.

## Current state

- Publication gate: `SCOPED_PASS` after the final clean-tree verification
- Outcome: 5/5 anchored claims verified within the recorded protocols
- Contract: 5 claims / 10 possible points
- Branch: `main` only
- Implementation: independent finite-tree enumeration with a direct-path
  verifier
- Strict paper-wide replication or author endorsement: not claimed

## Claim outcomes

| Claim | Status | Key evidence |
| --- | --- | --- |
| C1 | Verified | 300 bijection cells, 49,560 sequence-probability cells, inverse/round-trip errors below `9e-16`; all lookahead and inverse-sign controls detected. |
| C2 | Verified | 300 soft-Bellman cells; both initializations converge in at most six sweeps with zero recorded fixed-point error. |
| C3 | Verified | 60 exact full-support targets; ARM and EBM gaps from entropy remain below `1.8e-15`; uniform and random controls are strictly worse. |
| C4 | Verified | 1,200 perturbation cells; zero bound violations; maximum observed KL-to-bound ratio is below `0.089`; the no-horizon control is rejected. |
| C5 | Verified at stated scope | 35 exact `(V,T)` operation-count cells through `V=T=8`; the non-merging-tree scope and state-merging limitation are explicit. |

## Evidence and gate

Raw outputs are under [`outputs/`](outputs/). The claim map is in
[`docs/CLAIM_EVIDENCE.md`](docs/CLAIM_EVIDENCE.md), source provenance is in
[`docs/SOURCE_AUDIT.md`](docs/SOURCE_AUDIT.md), branch state is in
[`docs/BRANCH_AUDIT.md`](docs/BRANCH_AUDIT.md), and the reproducibility gate is
described in [`docs/PUBLICATION_GATE.md`](docs/PUBLICATION_GATE.md).

Run from a clean checkout:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r repro/requirements.lock.txt
.venv/bin/python -m repro.src.publication_gate
```

Use `--skip-producers` to validate the saved evidence without recomputing the
finite grids.

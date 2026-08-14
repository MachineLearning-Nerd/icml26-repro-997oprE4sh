# Research log

## 2026-08-14 — repository audit cleanup

- Confirmed the paper identity from arXiv `2512.15605v2`: *Autoregressive
  Language Models are Secretly Energy-Based Models: Insights into the Lookahead
  Capabilities of Next-Token Prediction*.
- Confirmed the five-claim live contract for OpenReview `997oprE4sh` remains
  the contract stored in `repro/configs/jury_claims.json`.
- Pinned the source archive, extracted `main.tex`, and v2 PDF by SHA-256.
- Replaced Trackio-specific publication state with repository-native evidence,
  branch, source, and publication-gate documents.
- Kept the reproduction's finite function-space boundary explicit: no neural
  training or paper-wide experimental replication is implied.

## Reproduction protocol inherited from the original audit

- Use complete variable-length response prefix trees with forced EOS at the
  horizon.
- Evaluate `V ∈ {2,3,4}` and `T ∈ {2,…,6}` with 20 random replicates for the
  bijection, Bellman, and control grids.
- Evaluate 60 exact target distributions, 1,200 KL perturbations, and 35
  exact conversion-cost cells.
- Require a separately implemented direct enumerator and adversarial controls
  before publishing the scoped verdict.

The machine-readable outputs, hashes, and exact thresholds are authoritative;
this log records provenance and decisions rather than replacing them.

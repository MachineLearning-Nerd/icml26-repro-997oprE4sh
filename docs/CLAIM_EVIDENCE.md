# Claim-to-evidence map

The live claim contract is
[`../repro/configs/jury_claims.json`](../repro/configs/jury_claims.json). The
contract is refreshed from the challenge's anchored JSON by the publication
gate. The source audit separately checks that the mathematical anchors occur
in the pinned arXiv v2 TeX.

| Claim | Paper scope | Producer and saved evidence | Independent check | Falsification/control |
| --- | --- | --- | --- | --- |
| C1 — exact ARM–EBM bijection | Proposition 3.2 / `prop:bijection` | `repro/src/reproduce.py:run_bijection_and_bellman` → `outputs/full_results.json` → `bijection_rows`; bottom-up `reward_to_logits`, explicit inverse, path-vs-chain probabilities, root partition, and arbitrary-logit round trip. | `repro/src/independent_verify.py:direct_logits` lists every compatible continuation rather than importing the producer. | Omitting future lookahead and using the wrong inverse sign must produce nonzero errors in all 300 control cells; row counts and grid uniqueness are checked. |
| C2 — soft Bellman correspondence | Section 3.3 / `eq:soft_q_learning_objective` | `run_bijection_and_bellman` → `bellman_rows`; two random initializations are iterated with the finite-horizon soft Bellman operator and compared with the closed-form `M(r)`. | The independent verifier recomputes the fixed-point identity and exact inverse on 12 deterministic examples. | Initialization agreement, fixed-point error, and `sweeps ≤ T` are required; the same no-lookahead control guards against a superficial equality. |
| C3 — equal NLL minima and teacher forcing | Proposition 4.1 / `prop:same_minima` | `repro/src/reproduce.py:run_nll_minima` → `nll_rows`; 60 full-support Dirichlet targets are factorized into exact ARM logits, mapped to rewards, and evaluated against entropy. | `test_target_construction_reproduces_distribution` reconstructs a nonuniform target and checks both distributions directly. | Uniform and random-logit NLL controls must be strictly above entropy; missing/duplicate rows and distribution error are rejected. |
| C4 — KL distillation bound | v2 `prop:kl_bound` (the live challenge wording may render a different proposition number) | `run_kl_bound` → `kl_rows`; exact EBM logits are perturbed at four noise scales and the sequence KL is compared with `2T‖q*−q‖∞`. | `verify_independent_examples` computes direct sequence KL on separately constructed examples. | A horizon-six adversarial control rejects `2‖q*−q‖∞` without `T` and accepts the stated bound; every perturbation's slack is checked. |
| C5 — conversion cost | Section 3.2, computational-cost paragraph | `repro/src/reproduce.py:run_costs` → `conversion_cost_rows`; exact integer counts cover 35 `(V,T)` cells. | `validate_result` checks each count against `V^T` and `VT` rather than trusting a displayed asymptotic label. | The statement is scoped to an arbitrary non-merging prefix tree and a one-sequence/local query; the fixed-context state-merging case is explicitly disclosed as out of scope. |

## Evidence classes

- **Clean-room evidence:** `reproduce.py` and `independent_verify.py` contain
  the finite-tree calculations and do not import an author implementation.
- **Source-pinned evidence:** `source_audit.py` checks the archive hash, the
  extracted and local `main.tex` hashes, the PDF hash, and all anchors required
  by the contract.
- **Structural evidence:** the independent verifier checks exact row counts,
  unique `(V,T,replicate[,noise_scale])` grids, numeric thresholds, controls,
  and the disclosed complexity scope.
- **Publication evidence:** `publication_gate.py` reruns or validates all of
  the above, rebuilds `outputs/evidence_bundle.jsonl`, hashes the public tree
  in `outputs/artifact_manifest.json`, and rejects legacy Trackio state,
  secrets, and local absolute paths.

The verdict is therefore evidence-backed within the declared finite protocol;
it should not be read as a claim that every result in the paper has been
reproduced.

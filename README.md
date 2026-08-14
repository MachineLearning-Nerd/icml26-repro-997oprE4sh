# ICML 2026 — Autoregressive Language Models are Secretly Energy-Based Models

Clean-room reproduction audit for **Autoregressive Language Models are Secretly
Energy-Based Models: Insights into the Lookahead Capabilities of Next-Token
Prediction** by Mathieu Blondel, Michael E. Sander, Germain Vivier-Ardisson,
Tianlin Liu, and Vincent Roulet.

- Paper: [arXiv:2512.15605v2](https://arxiv.org/abs/2512.15605v2) · [pinned PDF](docs/primary-v2.pdf)
- Current arXiv record: [arXiv:2512.15605](https://arxiv.org/abs/2512.15605)
- ICML record: [OpenReview `997oprE4sh`](https://openreview.net/forum?id=997oprE4sh)
- Challenge claim contract: [`repro/configs/jury_claims.json`](repro/configs/jury_claims.json)
- Canonical repository: `MachineLearning-Nerd/icml26-autoregressive-energy-based-models`
- Scope: five anchored claims, 10 possible points

The audit is intentionally pinned to arXiv v2 because that is the source
version bound by the challenge contract. The arXiv record has since received
later revisions; this repository does not silently mix those revisions into
the v2 evidence.

## What the paper does

The paper gives a unified function-space view of autoregressive models (ARMs)
and energy-based models (EBMs). It constructs an exact ARM–EBM bijection,
identifies the mapping with a finite-horizon soft Bellman equation, proves that
ARM and EBM negative-log-likelihood objectives have the same minima in function
space, and bounds the KL error when an EBM is distilled into an approximate
ARM. It also explains why the conversion costs differ between the two
representations and how next-token prediction can encode lookahead.

## Audit result

All five live anchored claims pass under the finite, tabular protocols recorded
in the evidence files. This is a transparent reproduction audit, not a
paper-wide formal verification, an author implementation, or an author
endorsement.

| Claim | Result | How the result is produced |
| --- | --- | --- |
| C1 — exact ARM–EBM bijection | `VERIFIED` | 300 random finite response-tree cells; 49,560 complete-sequence probability cells; inverse and arbitrary-logit round trips; root-partition checks. |
| C2 — soft Bellman correspondence | `VERIFIED` | Two independently initialized bottom-up Bellman iterations on the same 300-cell grid; convergence is checked in at most `T` sweeps and against the closed-form mapping. |
| C3 — equal NLL minima / teacher forcing | `VERIFIED` | 60 full-support Dirichlet target distributions over complete variable-length trees; exact target factorization, ARM/EBM NLL gaps, and uniform/random controls. |
| C4 — KL distillation bound | `VERIFIED` | 1,200 exact EBM/approximate-ARM perturbations over four logit-noise scales; the horizon-free bound is rejected by a dedicated control and the stated `2T` bound passes. |
| C5 — conversion cost | `VERIFIED` at the stated scope | 35 exact `(V,T)` cells; EBM→ARM counts `V^T` full-tree operations while ARM→EBM uses `VT` local sequence queries. |

The exact producer, independent check, and falsification control for every row
are in the [claim-to-evidence map](docs/CLAIM_EVIDENCE.md). The saved raw
outputs are under [`outputs/`](outputs/).

## How to reproduce

The supported environment is Python 3.12 with the single pinned numerical
dependency in [`repro/requirements.lock.txt`](repro/requirements.lock.txt).
From the repository root:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r repro/requirements.lock.txt
.venv/bin/python repro/src/source_audit.py --output outputs/source_audit.json
.venv/bin/python repro/src/reproduce.py --output outputs/full_results.json
.venv/bin/python repro/src/independent_verify.py \
  --results outputs/full_results.json \
  --output outputs/independent_verification.json
.venv/bin/python -m unittest discover -s repro/tests -v
.venv/bin/python -m repro.src.publication_gate
```

The publication gate reruns the producers, refreshes the live five-claim
contract, verifies the pinned archive/TeX/PDF, rebuilds the evidence bundle,
checks documentation and hygiene, and writes
[`outputs/publication_gate.json`](outputs/publication_gate.json). To validate
the saved outputs without rerunning the full finite grids:

```bash
.venv/bin/python -m repro.src.publication_gate --skip-producers
```

The gate still verifies the source artifacts, output structure, evidence
bundle, tests, and repository hygiene in skip mode.

## How each claim is produced

1. **C1 — exact bijection.** `run_bijection_and_bellman()` in
   [`repro/src/reproduce.py`](repro/src/reproduce.py) samples tabular edge
   rewards on complete variable-length prefix trees, computes `q = M(r)` by
   bottom-up log-sum-exp, applies the explicit inverse, and compares the EBM
   path distribution with the ARM chain-rule distribution. The independent
   verifier in [`repro/src/independent_verify.py`](repro/src/independent_verify.py)
   recomputes future values by direct compatible-path enumeration without
   importing the producer.
2. **C2 — soft Bellman correspondence.** The same producer applies the soft
   Bellman operator from two random initializations until both reach `M(r)`;
   the fixed-point error, initialization agreement, and sweep count are saved
   in `bellman_rows`. The independent verifier directly recomputes the Bellman
   identity on twelve deterministic examples.
3. **C3 — equal NLL minima.** `run_nll_minima()` constructs 60 full-support
   target distributions, derives their exact conditional ARM logits, maps them
   to EBM rewards, and verifies that both NLLs equal the target entropy. Uniform
   and random-logit controls must have strictly larger NLL, so a trivial
   distribution cannot produce the verdict.
4. **C4 — KL bound.** `run_kl_bound()` starts from exact Bellman logits, adds
   bounded perturbations, evaluates the exact sequence KL divergence, and
   checks `KL ≤ 2T‖q*−q‖∞` for all 1,200 cells. A deliberately adversarial
   horizon-six case demonstrates that omitting the factor `T` fails.
5. **C5 — conversion cost.** `run_costs()` computes exact operation counts
   for `V ∈ {2,3,4,5,8}` and `T ∈ {2,…,8}`. The exponential count is scoped
   to an arbitrary non-merging prefix tree; a fixed-context lattice may merge
   states and is recorded as an out-of-scope control rather than being
   overgeneralized.

## Repository contents

- [`repro/src/`](repro/src/) — deterministic producers, independent verifier,
  source audit, and publication gate.
- [`repro/configs/`](repro/configs/) — live claim contract and pinned source
  anchors.
- [`source/arxiv-v2/`](source/arxiv-v2/) — the pinned arXiv v2 source archive
  and extracted primary TeX used by the source audit.
- [`docs/primary-v2.pdf`](docs/primary-v2.pdf) — the matching paper PDF.
- [`outputs/`](outputs/) — saved claim results, source audit, independent
  verification, evidence bundle, manifest, and gate record.
- [`docs/`](docs/) — claim map, source provenance, branch audit, publication
  gate, and research log.

## Branches

The public repository intentionally contains one branch: `main`. It is the
canonical audit branch and the default branch. There are no `orx`, temporary
experiment, baseline, release, or private publication branches. The branch
inventory and its verification are recorded in
[`docs/BRANCH_AUDIT.md`](docs/BRANCH_AUDIT.md).

## Citation

```bibtex
@article{blondel2026autoregressive,
  title   = {Autoregressive Language Models are Secretly Energy-Based Models:
             Insights into the Lookahead Capabilities of Next-Token Prediction},
  author  = {Blondel, Mathieu and Sander, Michael E. and
             Vivier-Ardisson, Germain and Liu, Tianlin and Roulet, Vincent},
  journal = {arXiv preprint arXiv:2512.15605},
  year    = {2026},
  url     = {https://arxiv.org/abs/2512.15605v2}
}
```

Please cite the [arXiv v2 record](https://arxiv.org/abs/2512.15605v2) and
consult the [OpenReview record](https://openreview.net/forum?id=997oprE4sh).

## Thank you

Thank you to Mathieu Blondel, Michael E. Sander, Germain Vivier-Ardisson,
Tianlin Liu, and Vincent Roulet for developing this clear ARM–EBM framework
and for making the paper source available for independent study. This
repository is an independent, clean-room audit; it is not the authors'
official implementation and does not imply author review or endorsement.

## Scope and limitations

- The verdict covers the five live challenge claims in the finite function-space
  setting, not every theorem, numerical illustration, or limitation in the
  paper.
- No neural network is trained here. The numerical validation is an exact
  tabular reproduction of the claims' finite setting, not a rerun of the
  paper's Transformer experiments.
- The KL claim is mapped to the pinned v2 source anchor `prop:kl_bound`; the
  challenge text may use a different rendered proposition number in its live
  wording.
- The complexity claim is deliberately scoped to a non-merging prefix tree;
  state merging can change the computational representation.
- No competition score, external publication, or author endorsement is
  claimed.

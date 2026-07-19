# Reproduction: Autoregressive Language Models are Secretly Energy-Based Models

ICML 2026 / OpenReview `997oprE4sh` / arXiv `2512.15605v2`.

This CPU-only reproduction verifies all five live anchored claims in the
paper's stated finite function-space scope. It exhausts complete
variable-length response trees rather than training a small neural proxy:
the bijection and Bellman checks cover 300 random finite functions and 49,560
sequence-probability cells; the KL bound covers 1,200 perturbations; NLL minima
are checked on 60 full-support target distributions; and exact operation counts
cover 35 `(V,T)` pairs. Independent direct enumeration and destructive controls
guard against a shared dynamic-programming bug.

## Run

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r repro/requirements.lock.txt
python repro/src/source_audit.py --output outputs/source_audit.json
python repro/src/reproduce.py --output outputs/full_results.json
python repro/src/independent_verify.py \
  --results outputs/full_results.json --output outputs/independent_verification.json
python -m unittest discover -s repro/tests -v
python repro/src/prepublish_gate.py --output outputs/prepublish_gate.json
```

The `O(V^T)` claim is evaluated for an explicit arbitrary prefix tree, where
contexts do not merge. The `O(VT)` count is the paper's single-sequence/local
ARM-to-EBM conversion query. A fixed-context lattice can merge states and is
reported as an out-of-scope negative control, so the exponential statement is
not overgeneralized to structured state spaces.

## Status

Publicly submitted for verdict: all 5/5 live claims and all destructive controls pass, the
independent verifier agrees, 9/9 tests pass, and the fail-closed publication
gate created a registered 1,723,403-byte Trackio bundle. The guarded publisher
successfully pushed GitHub first and atomically joined canonical queue entry
44. The shared drain published `DineshAI/997oprE4sh`; public HF
tag/SHA/Conclusion/artifact readback passed, including the exact bundle size.

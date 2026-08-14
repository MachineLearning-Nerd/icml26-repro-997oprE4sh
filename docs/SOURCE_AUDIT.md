# Source audit

The reproduction is pinned to arXiv v2, submitted 2026-01-29. The current
arXiv record has later revisions, so the audit records the exact version used
instead of treating the latest revision as interchangeable.

## Paper artifacts

| Artifact | Location | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| arXiv v2 source archive | [`source/arxiv-v2/arxiv-2512.15605v2-source.tar`](../source/arxiv-v2/arxiv-2512.15605v2-source.tar) | 1,016,599 | `fb63f908ce4303b8630b54d6025314eb7e93d2b32d3dca55843f44d9beadee5d` |
| Primary TeX | [`source/arxiv-v2/main.tex`](../source/arxiv-v2/main.tex) | 99,733 | `5f0c44df3f610d0ca6d688e5a78d3d4a0f193f78189c2d9d5d6c62b8203733ad` |
| Primary PDF | [`docs/primary-v2.pdf`](primary-v2.pdf) | 1,564,716 | `a5fb0b512cfd09d267f2bab8077f35c80afb67c9fb525ce2c4c11a4cb438966c` |

The byte counts for the archive and TeX are recorded by
`outputs/source_audit.json` and rechecked by the publication gate. The archive
contains 17 members; its `main.tex` member and the checked-in TeX copy must
both match the contract hash. The gate also checks the PDF hash.

## Required mathematical anchors

The source contract checks the exact v2 TeX for:

- the function-space bijection and `p^ebm_R = p^arm_q`;
- the soft Bellman equation;
- the equivalence-of-minima proposition;
- the KL inequality with its `2T` factor; and
- both conversion-cost statements, `O(VT)` and `O(V^T)`.

The challenge contract is a separate live source at the URLs in
[`repro/configs/jury_claims.json`](../repro/configs/jury_claims.json). A live
wording change intentionally fails the gate instead of silently changing the
meaning of the saved result.

## Provenance boundary

No author repository is required for this reproduction and no external
checkout is copied into the public tree. The implementation is a clean-room
finite-tree audit based on the paper's stated function-space definitions.

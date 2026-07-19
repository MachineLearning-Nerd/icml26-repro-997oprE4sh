# Claim 5 - Conversion cost


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_d4ac91cae234", "created_at": "2026-07-19T19:20:10+00:00", "title": "Protocol and boundary"}
-->
Exact counts cover 35 (V,T) cells: a non-merging arbitrary prefix tree requires V^T EBM-to-ARM work, while the paper single-sequence/local ARM-to-EBM query uses VT. At V=T=8 the counts are 16,777,216 versus 64 (262,144x). State merging on a fixed-context lattice is explicitly outside this representation and retained as a scope control.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_700ff4eac7d1", "created_at": "2026-07-19T19:21:07+00:00", "title": "Verdict - verified"}
-->
**VERIFIED with explicit scope.** All 35 count identities match `V^T` and `VT`. The separation reaches 262,144x at V=T=8. A merged-context lattice is disclosed as a boundary where the arbitrary-prefix-tree count does not apply.

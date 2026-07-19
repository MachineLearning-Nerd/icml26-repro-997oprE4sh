# Claim 2 - Soft Bellman


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_3703bbab5030", "created_at": "2026-07-19T19:20:07+00:00", "title": "Protocol"}
-->
The exact mapped logits are checked as fixed points of the finite-horizon soft Bellman operator. Two unrelated initializations must converge to the same solution in at most T synchronous sweeps. Omitting future soft value is a destructive control.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_eb142f7eda6d", "created_at": "2026-07-19T19:21:05+00:00", "title": "Verdict - verified"}
-->
**VERIFIED.** All 300 mapped functions are exact soft-Bellman fixed points (max error `0.0`). Two arbitrary initializations converge identically in at most 6 sweeps, never more than horizon T.

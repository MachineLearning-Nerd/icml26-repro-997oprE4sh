# Claim 1 - Exact bijection


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_8ff5a3549bc9", "created_at": "2026-07-19T19:20:06+00:00", "title": "Protocol"}
-->
Complete variable-length prefix trees span V in {2,3,4}, T in {2,...,6}, and 20 independently generated reward/logit functions per cell. We check both directions of M, every sequence probability, and the root log-partition.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_505bc09169fd", "created_at": "2026-07-19T19:21:05+00:00", "title": "Verdict - verified"}
-->
**VERIFIED.** 300/300 function cells pass. Across 49,560 sequence-probability cells, max probability error is `7.78e-16`; both inverse and arbitrary-logit round trips are below `8.89e-16`. Root partition identities pass.

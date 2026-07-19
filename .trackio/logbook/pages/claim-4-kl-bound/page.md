# Claim 4 - KL bound


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_3ee71dde34aa", "created_at": "2026-07-19T19:20:09+00:00", "title": "Protocol"}
-->
Across 1,200 exact perturbation cells, sequence KL must be no larger than 2T times maximum logit error. A constructed length-6 control deliberately violates the incorrect horizon-free 2-epsilon rule while satisfying the stated 2T-epsilon bound.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_6eeb70108427", "created_at": "2026-07-19T19:21:06+00:00", "title": "Verdict - verified"}
-->
**VERIFIED.** Zero violations in 1,200 perturbation cells; largest KL/bound ratio is `0.0887`. The constructed length-6 control has KL `19.28`, rejects the incorrect horizon-free bound `8.0`, and passes the paper bound `48.0`.

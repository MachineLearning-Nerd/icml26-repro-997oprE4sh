# Negative controls


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_49e85c652c38", "created_at": "2026-07-19T19:20:12+00:00", "title": "False-positive controls"}
-->
Required failures: omit future value; use the wrong inverse sign; drop the horizon factor; restrict the model to a uniform distribution; duplicate or remove grid cells; and overgeneralize exponential cost to a merged-state lattice.


---
<!-- trackio-cell
{"type": "code", "id": "cell_9311a74da6d4", "created_at": "2026-07-19T19:20:43+00:00", "title": "Adversarial unit suite", "command": ["python", "-m", "unittest", "discover", "-s", "repro/tests", "-v"], "exit_code": 0, "duration_s": 0.141}
-->
````bash
$ python -m unittest discover -s repro/tests -v
````

exit 0 · 0.1s


````output
test_cost_claim_is_scoped_and_exact (test_reproduction.ReproductionTests.test_cost_claim_is_scoped_and_exact) ... ok
test_destructive_controls_are_detected_everywhere (test_reproduction.ReproductionTests.test_destructive_controls_are_detected_everywhere) ... ok
test_exact_full_grids_and_all_claims_pass (test_reproduction.ReproductionTests.test_exact_full_grids_and_all_claims_pass) ... ok
test_independent_direct_enumerator_passes (test_reproduction.ReproductionTests.test_independent_direct_enumerator_passes) ... ok
test_live_contract_has_five_exact_claims (test_reproduction.ReproductionTests.test_live_contract_has_five_exact_claims) ... ok
test_missing_or_duplicate_grid_cell_is_rejected (test_reproduction.ReproductionTests.test_missing_or_duplicate_grid_cell_is_rejected) ... ok
test_target_construction_reproduces_distribution (test_reproduction.ReproductionTests.test_target_construction_reproduces_distribution) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.019s

OK

````

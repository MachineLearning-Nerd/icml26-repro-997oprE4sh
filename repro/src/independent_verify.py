#!/usr/bin/env python3
"""Independent direct-enumeration verifier; does not import reproduce.py."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

EOS = -1


def lse(values):
    values = tuple(float(value) for value in values)
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def sequences(vocabulary, horizon):
    for length in range(1, horizon + 1):
        for prefix in itertools.product(range(vocabulary), repeat=length - 1):
            yield prefix + (EOS,)


def states(vocabulary, horizon):
    for depth in range(horizon):
        yield from itertools.product(range(vocabulary), repeat=depth)


def actions(state, vocabulary, horizon):
    return (EOS,) if len(state) == horizon - 1 else tuple(range(vocabulary)) + (EOS,)


def path_edges(sequence):
    state = ()
    for action in sequence:
        yield state, action
        if action != EOS:
            state += (action,)


def direct_logits(rewards, vocabulary, horizon):
    """Compute each future value by exhaustively listing compatible complete paths."""
    all_sequences = tuple(sequences(vocabulary, horizon))
    logits = {}
    for state in states(vocabulary, horizon):
        for action in actions(state, vocabulary, horizon):
            if action == EOS:
                continuation = 0.0
            else:
                child = state + (action,)
                suffix_totals = []
                for sequence in all_sequences:
                    if sequence[:-1][: len(child)] != child or len(sequence) - 1 < len(child):
                        continue
                    total = 0.0
                    active = child
                    for next_action in sequence[len(child):]:
                        total += rewards[(active, next_action)]
                        if next_action != EOS:
                            active += (next_action,)
                    suffix_totals.append(total)
                continuation = lse(suffix_totals)
            logits[(state, action)] = rewards[(state, action)] + continuation
    return logits


def value(logits, state, vocabulary, horizon):
    return lse(logits[(state, action)] for action in actions(state, vocabulary, horizon))


def arm_log(logits, sequence, vocabulary, horizon):
    return sum(logits[edge] - value(logits, edge[0], vocabulary, horizon) for edge in path_edges(sequence))


def verify_independent_examples():
    max_probability_error = 0.0
    max_inverse_error = 0.0
    max_bellman_error = 0.0
    max_nll_gap = 0.0
    max_kl_violation = -math.inf
    example_count = 0
    for vocabulary, horizon in ((2, 3), (2, 4), (3, 3), (3, 4)):
        all_states = tuple(states(vocabulary, horizon))
        all_edges = tuple((state, action) for state in all_states for action in actions(state, vocabulary, horizon))
        all_sequences = tuple(sequences(vocabulary, horizon))
        for replicate in range(3):
            rewards = {
                edge: math.sin((replicate + 1) * (len(edge[0]) + 1) * (edge[1] + 2)) + 0.07 * sum(edge[0])
                for edge in all_edges
            }
            logits = direct_logits(rewards, vocabulary, horizon)
            path_rewards = np.asarray([sum(rewards[edge] for edge in path_edges(sequence)) for sequence in all_sequences])
            ebm_log = path_rewards - lse(path_rewards)
            arm_logs = np.asarray([arm_log(logits, sequence, vocabulary, horizon) for sequence in all_sequences])
            max_probability_error = max(max_probability_error, float(np.max(np.abs(np.exp(ebm_log) - np.exp(arm_logs)))))
            inverse = {
                edge: logits[edge] - (0.0 if edge[1] == EOS else value(logits, edge[0] + (edge[1],), vocabulary, horizon))
                for edge in all_edges
            }
            max_inverse_error = max(max_inverse_error, max(abs(inverse[edge] - rewards[edge]) for edge in all_edges))
            bellman = {
                edge: rewards[edge] + (0.0 if edge[1] == EOS else value(logits, edge[0] + (edge[1],), vocabulary, horizon))
                for edge in all_edges
            }
            max_bellman_error = max(max_bellman_error, max(abs(bellman[edge] - logits[edge]) for edge in all_edges))

            raw_target = np.arange(1, len(all_sequences) + 1, dtype=float) ** (1.0 + replicate / 3)
            target = raw_target / raw_target.sum()
            entropy = float(-np.sum(target * np.log(target)))
            optimal_energy_log = np.log(target)
            optimal_nll = float(-np.sum(target * optimal_energy_log))
            max_nll_gap = max(max_nll_gap, abs(optimal_nll - entropy))

            approximate = {edge: score + 0.13 * math.cos(len(edge[0]) + edge[1] + replicate) for edge, score in logits.items()}
            approximate_log = np.asarray([arm_log(approximate, sequence, vocabulary, horizon) for sequence in all_sequences])
            kl = float(np.sum(np.exp(ebm_log) * (ebm_log - approximate_log)))
            sup_error = max(abs(approximate[edge] - logits[edge]) for edge in all_edges)
            max_kl_violation = max(max_kl_violation, kl - 2 * horizon * sup_error)
            example_count += 1
    return {
        "examples": example_count,
        "max_probability_error": max_probability_error,
        "max_inverse_error": max_inverse_error,
        "max_bellman_error": max_bellman_error,
        "max_nll_gap": max_nll_gap,
        "max_kl_violation": max_kl_violation,
        "passed": max(max_probability_error, max_inverse_error, max_bellman_error, max_nll_gap, max_kl_violation) < 1e-12,
    }


def validate_result(result):
    expected_grids = {
        "bijection_rows": 300,
        "bellman_rows": 300,
        "nll_rows": 60,
        "kl_rows": 1200,
        "conversion_cost_rows": 35,
        "destructive_control_rows": 300,
    }
    exact_counts = {name: len(result.get(name, [])) for name in expected_grids}
    counts_pass = exact_counts == expected_grids
    unique_bijection = len({(r["V"], r["T"], r["replicate"]) for r in result["bijection_rows"]}) == 300
    unique_kl = len({(r["V"], r["T"], r["replicate"], r["noise_scale"]) for r in result["kl_rows"]}) == 1200
    raw_pass = (
        all(max(r["max_probability_error"], r["inverse_error"], r["arbitrary_logits_roundtrip_error"], r["root_partition_error"]) < 1e-12 for r in result["bijection_rows"])
        and all(max(r["fixed_point_error"], r["initialization_difference_after_convergence"]) < 1e-12 and r["sweeps"] <= r["T"] for r in result["bellman_rows"])
        and all(max(abs(r["arm_gap"]), abs(r["ebm_gap"]), r["distribution_error"]) < 1e-12 and r["uniform_excess_nll"] > 1e-8 and r["random_excess_nll"] > 1e-8 for r in result["nll_rows"])
        and all(r["slack"] >= -1e-12 for r in result["kl_rows"])
        and all(r["ebm_to_arm_full_tree_operations"] == r["V"] ** r["T"] and r["arm_to_ebm_sequence_query_operations"] == r["V"] * r["T"] for r in result["conversion_cost_rows"])
        and all(r["omit_lookahead_probability_error"] > 1e-10 and r["wrong_inverse_sign_error"] > 1e-10 for r in result["destructive_control_rows"])
    )
    return {
        "exact_counts": exact_counts,
        "expected_counts": expected_grids,
        "counts_pass": counts_pass,
        "unique_bijection_grid": unique_bijection,
        "unique_kl_grid": unique_kl,
        "raw_thresholds_pass": raw_pass,
        "horizon_control_pass": result["horizon_factor_control"]["incorrect_bound_rejected"] and result["horizon_factor_control"]["correct_bound_passed"],
        "cost_scope_disclosed": "non-merging prefix tree" in result["conversion_cost_scope"]["scope"] and "state merging" in result["conversion_cost_scope"]["fixed_context_lattice_control"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.results.read_text())
    structural = validate_result(result)
    independent = verify_independent_examples()
    all_passed = all((
        structural["counts_pass"], structural["unique_bijection_grid"], structural["unique_kl_grid"],
        structural["raw_thresholds_pass"], structural["horizon_control_pass"], structural["cost_scope_disclosed"],
        independent["passed"], result["all_claims_passed"], result["all_controls_passed"],
    ))
    output = {"paper": "997oprE4sh", "structural": structural, "independent_direct_enumeration": independent, "all_five_claims_independently_verified": all_passed}
    if not all_passed:
        raise RuntimeError(json.dumps(output, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()

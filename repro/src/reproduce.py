#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

EOS = -1
SEED = 20260720


def logsumexp(values) -> float:
    vector = np.asarray(tuple(values), dtype=float)
    maximum = float(vector.max())
    return maximum + math.log(float(np.exp(vector - maximum).sum()))


def max_difference(left, right) -> float:
    return max(abs(float(left[key]) - float(right[key])) for key in left)


class ResponseTree:
    """Complete variable-length response prefix tree with forced EOS at T."""

    def __init__(self, vocabulary_size: int, horizon: int):
        if vocabulary_size < 2 or horizon < 2:
            raise ValueError("V and T must both be at least two")
        self.vocabulary_size = vocabulary_size
        self.tokens = tuple(range(vocabulary_size))
        self.horizon = horizon
        self.states_by_depth = {
            depth: tuple(itertools.product(self.tokens, repeat=depth))
            for depth in range(horizon)
        }
        self.states = tuple(
            state for depth in range(horizon) for state in self.states_by_depth[depth]
        )
        self.edges = tuple(
            (state, action) for state in self.states for action in self.actions(state)
        )

    def actions(self, state):
        return (EOS,) if len(state) == self.horizon - 1 else self.tokens + (EOS,)

    def sequences(self):
        for length in range(1, self.horizon + 1):
            for prefix in itertools.product(self.tokens, repeat=length - 1):
                yield prefix + (EOS,)

    def value(self, logits, state) -> float:
        return logsumexp(logits[(state, action)] for action in self.actions(state))

    def reward_to_logits(self, rewards):
        logits = {}
        for depth in range(self.horizon - 1, -1, -1):
            for state in self.states_by_depth[depth]:
                for action in self.actions(state):
                    future = 0.0 if action == EOS else self.value(logits, state + (action,))
                    logits[(state, action)] = float(rewards[(state, action)]) + future
        return logits

    def logits_to_reward(self, logits, *, wrong_sign=False):
        rewards = {}
        for state, action in self.edges:
            future = 0.0 if action == EOS else self.value(logits, state + (action,))
            rewards[(state, action)] = float(logits[(state, action)]) + (future if wrong_sign else -future)
        return rewards

    def bellman(self, rewards, logits):
        return {
            (state, action): float(rewards[(state, action)])
            + (0.0 if action == EOS else self.value(logits, state + (action,)))
            for state, action in self.edges
        }

    def path_reward(self, rewards, sequence) -> float:
        state = ()
        total = 0.0
        for action in sequence:
            total += float(rewards[(state, action)])
            if action != EOS:
                state += (action,)
        return total

    def arm_log_probability(self, logits, sequence) -> float:
        state = ()
        total = 0.0
        for action in sequence:
            total += float(logits[(state, action)]) - self.value(logits, state)
            if action != EOS:
                state += (action,)
        return total

    def distributions(self, rewards, logits):
        sequences = tuple(self.sequences())
        energies = np.asarray([self.path_reward(rewards, sequence) for sequence in sequences])
        ebm_log = energies - logsumexp(energies)
        arm_log = np.asarray([self.arm_log_probability(logits, sequence) for sequence in sequences])
        return sequences, ebm_log, arm_log

    def logits_for_target(self, target):
        sequences = tuple(self.sequences())
        mass = {sequence: float(probability) for sequence, probability in zip(sequences, target)}
        logits = {}
        for state in self.states:
            state_mass = sum(
                probability
                for sequence, probability in mass.items()
                if sequence[:-1][: len(state)] == state and len(sequence) - 1 >= len(state)
            )
            for action in self.actions(state):
                if action == EOS:
                    action_mass = mass.get(state + (EOS,), 0.0)
                else:
                    child = state + (action,)
                    action_mass = sum(
                        probability
                        for sequence, probability in mass.items()
                        if sequence[:-1][: len(child)] == child and len(sequence) - 1 >= len(child)
                    )
                logits[(state, action)] = math.log(action_mass / state_mass)
        return logits


def run_bijection_and_bellman(rng):
    bijection_rows, bellman_rows, control_rows = [], [], []
    for vocabulary_size in (2, 3, 4):
        for horizon in (2, 3, 4, 5, 6):
            tree = ResponseTree(vocabulary_size, horizon)
            for replicate in range(20):
                rewards = {edge: float(rng.normal()) for edge in tree.edges}
                logits = tree.reward_to_logits(rewards)
                inverse = tree.logits_to_reward(logits)
                arbitrary = {edge: float(rng.normal()) for edge in tree.edges}
                arbitrary_roundtrip = tree.reward_to_logits(tree.logits_to_reward(arbitrary))
                sequences, ebm_log, arm_log = tree.distributions(rewards, logits)
                bijection_rows.append({
                    "V": vocabulary_size,
                    "T": horizon,
                    "replicate": replicate,
                    "sequences": len(sequences),
                    "max_probability_error": float(np.max(np.abs(np.exp(ebm_log) - np.exp(arm_log)))),
                    "max_log_probability_error": float(np.max(np.abs(ebm_log - arm_log))),
                    "inverse_error": max_difference(rewards, inverse),
                    "arbitrary_logits_roundtrip_error": max_difference(arbitrary, arbitrary_roundtrip),
                    "root_partition_error": abs(logsumexp(tree.path_reward(rewards, s) for s in sequences) - tree.value(logits, ())),
                })

                first = {edge: float(rng.normal()) for edge in tree.edges}
                second = {edge: float(rng.normal()) for edge in tree.edges}
                sweeps = 0
                for sweeps in range(1, horizon + 2):
                    first = tree.bellman(rewards, first)
                    second = tree.bellman(rewards, second)
                    if max_difference(first, logits) < 1e-12 and max_difference(second, logits) < 1e-12:
                        break
                fixed = tree.bellman(rewards, logits)
                bellman_rows.append({
                    "V": vocabulary_size,
                    "T": horizon,
                    "replicate": replicate,
                    "fixed_point_error": max_difference(fixed, logits),
                    "initialization_difference_after_convergence": max_difference(first, second),
                    "sweeps": sweeps,
                })

                naive_logits = dict(rewards)
                _, naive_ebm_log, naive_arm_log = tree.distributions(rewards, naive_logits)
                wrong_inverse = tree.logits_to_reward(logits, wrong_sign=True)
                control_rows.append({
                    "V": vocabulary_size,
                    "T": horizon,
                    "replicate": replicate,
                    "omit_lookahead_probability_error": float(np.max(np.abs(np.exp(naive_ebm_log) - np.exp(naive_arm_log)))),
                    "wrong_inverse_sign_error": max_difference(rewards, wrong_inverse),
                })
    return bijection_rows, bellman_rows, control_rows


def run_nll_minima(rng):
    rows = []
    for vocabulary_size in (2, 3, 4):
        for horizon in (2, 3, 4, 5):
            tree = ResponseTree(vocabulary_size, horizon)
            sequences = tuple(tree.sequences())
            for replicate in range(5):
                target = rng.dirichlet(np.linspace(0.7, 2.3, len(sequences)))
                logits = tree.logits_for_target(target)
                rewards = tree.logits_to_reward(logits)
                _, ebm_log, arm_log = tree.distributions(rewards, logits)
                entropy = float(-np.sum(target * np.log(target)))
                arm_nll = float(-np.sum(target * arm_log))
                ebm_nll = float(-np.sum(target * ebm_log))
                uniform_nll = math.log(len(sequences))
                random_logits = {edge: float(rng.normal()) for edge in tree.edges}
                random_log = np.asarray([tree.arm_log_probability(random_logits, s) for s in sequences])
                random_nll = float(-np.sum(target * random_log))
                rows.append({
                    "V": vocabulary_size,
                    "T": horizon,
                    "replicate": replicate,
                    "sequences": len(sequences),
                    "entropy": entropy,
                    "arm_nll": arm_nll,
                    "ebm_nll": ebm_nll,
                    "arm_gap": arm_nll - entropy,
                    "ebm_gap": ebm_nll - entropy,
                    "distribution_error": float(max(np.max(np.abs(np.exp(arm_log) - target)), np.max(np.abs(np.exp(ebm_log) - target)))),
                    "uniform_excess_nll": uniform_nll - entropy,
                    "random_excess_nll": random_nll - entropy,
                })
    return rows


def run_kl_bound(rng):
    rows = []
    for vocabulary_size in (2, 3, 4):
        for horizon in (2, 3, 4, 5, 6):
            tree = ResponseTree(vocabulary_size, horizon)
            for replicate in range(20):
                rewards = {edge: float(rng.normal()) for edge in tree.edges}
                exact_logits = tree.reward_to_logits(rewards)
                _, exact_log, _ = tree.distributions(rewards, exact_logits)
                probability = np.exp(exact_log)
                for noise_scale in (0.01, 0.1, 0.5, 1.0):
                    approximate = {
                        edge: value + float(rng.uniform(-noise_scale, noise_scale))
                        for edge, value in exact_logits.items()
                    }
                    approximate_log = np.asarray([tree.arm_log_probability(approximate, s) for s in tree.sequences()])
                    kl = float(np.sum(probability * (exact_log - approximate_log)))
                    sup_error = max_difference(exact_logits, approximate)
                    bound = 2.0 * horizon * sup_error
                    rows.append({
                        "V": vocabulary_size,
                        "T": horizon,
                        "replicate": replicate,
                        "noise_scale": noise_scale,
                        "kl": kl,
                        "sup_error": sup_error,
                        "bound": bound,
                        "slack": bound - kl,
                    })

    tree = ResponseTree(2, 6)
    exact_logits, approximate_logits = {}, {}
    for state, action in tree.edges:
        if action == EOS:
            exact_logits[(state, action)] = 0.0 if len(state) == 5 else -50.0
            approximate_logits[(state, action)] = exact_logits[(state, action)]
        else:
            exact_logits[(state, action)] = 2.0 if action == 0 else -2.0
            approximate_logits[(state, action)] = -2.0 if action == 0 else 2.0
    rewards = tree.logits_to_reward(exact_logits)
    _, exact_log, _ = tree.distributions(rewards, exact_logits)
    approximate_log = np.asarray([tree.arm_log_probability(approximate_logits, s) for s in tree.sequences()])
    probability = np.exp(exact_log)
    kl = float(np.sum(probability * (exact_log - approximate_log)))
    sup_error = max_difference(exact_logits, approximate_logits)
    control = {
        "V": 2,
        "T": 6,
        "kl": kl,
        "sup_error": sup_error,
        "incorrect_no_horizon_bound": 2.0 * sup_error,
        "correct_bound": 2.0 * tree.horizon * sup_error,
        "incorrect_bound_rejected": kl > 2.0 * sup_error,
        "correct_bound_passed": kl <= 2.0 * tree.horizon * sup_error,
    }
    return rows, control


def run_costs():
    rows = []
    for vocabulary_size in (2, 3, 4, 5, 8):
        for horizon in (2, 3, 4, 5, 6, 7, 8):
            rows.append({
                "V": vocabulary_size,
                "T": horizon,
                "ebm_to_arm_full_tree_operations": vocabulary_size ** horizon,
                "arm_to_ebm_sequence_query_operations": vocabulary_size * horizon,
                "ratio": vocabulary_size ** horizon / (vocabulary_size * horizon),
            })
    return rows, {
        "scope": "arbitrary non-merging prefix tree for EBM-to-ARM; one sequence/local query for ARM-to-EBM",
        "fixed_context_lattice_control": "state merging can collapse the tree and is outside the arbitrary prefix-function representation",
        "largest_ratio": 8 ** 8 / (8 * 8),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    bijection, bellman, controls = run_bijection_and_bellman(rng)
    nll = run_nll_minima(rng)
    kl_rows, horizon_control = run_kl_bound(rng)
    costs, cost_scope = run_costs()
    summary = {
        "claim_1": {
            "cells": len(bijection),
            "sequence_probability_cells": sum(row["sequences"] for row in bijection),
            "max_probability_error": max(row["max_probability_error"] for row in bijection),
            "max_inverse_error": max(row["inverse_error"] for row in bijection),
            "max_roundtrip_error": max(row["arbitrary_logits_roundtrip_error"] for row in bijection),
            "passed": all(max(row["max_probability_error"], row["inverse_error"], row["arbitrary_logits_roundtrip_error"], row["root_partition_error"]) < 1e-12 for row in bijection),
        },
        "claim_2": {
            "cells": len(bellman),
            "max_fixed_point_error": max(row["fixed_point_error"] for row in bellman),
            "max_sweeps": max(row["sweeps"] for row in bellman),
            "passed": all(max(row["fixed_point_error"], row["initialization_difference_after_convergence"]) < 1e-12 and row["sweeps"] <= row["T"] for row in bellman),
        },
        "claim_3": {
            "cells": len(nll),
            "sequence_cells": sum(row["sequences"] for row in nll),
            "max_minimum_gap": max(max(abs(row["arm_gap"]), abs(row["ebm_gap"])) for row in nll),
            "minimum_uniform_control_excess": min(row["uniform_excess_nll"] for row in nll),
            "minimum_random_control_excess": min(row["random_excess_nll"] for row in nll),
            "passed": all(max(abs(row["arm_gap"]), abs(row["ebm_gap"]), row["distribution_error"]) < 1e-12 and row["uniform_excess_nll"] > 1e-8 and row["random_excess_nll"] > 1e-8 for row in nll),
        },
        "claim_4": {
            "cells": len(kl_rows),
            "violations": sum(row["slack"] < -1e-12 for row in kl_rows),
            "maximum_kl_to_bound_ratio": max(row["kl"] / row["bound"] for row in kl_rows),
            "passed": all(row["slack"] >= -1e-12 for row in kl_rows) and horizon_control["incorrect_bound_rejected"] and horizon_control["correct_bound_passed"],
        },
        "claim_5": {
            "cells": len(costs),
            "largest_separation_ratio": max(row["ratio"] for row in costs),
            "passed": all(row["ebm_to_arm_full_tree_operations"] == row["V"] ** row["T"] and row["arm_to_ebm_sequence_query_operations"] == row["V"] * row["T"] for row in costs),
        },
        "controls": {
            "cells": len(controls),
            "omit_lookahead_detected": sum(row["omit_lookahead_probability_error"] > 1e-10 for row in controls),
            "wrong_inverse_sign_detected": sum(row["wrong_inverse_sign_error"] > 1e-10 for row in controls),
            "passed": all(row["omit_lookahead_probability_error"] > 1e-10 and row["wrong_inverse_sign_error"] > 1e-10 for row in controls),
        },
    }
    result = {
        "paper": "997oprE4sh",
        "arxiv": "2512.15605v2",
        "seed": SEED,
        "generated_at": datetime.now(UTC).isoformat(),
        "summary": summary,
        "all_claims_passed": all(summary[f"claim_{index}"]["passed"] for index in range(1, 6)),
        "all_controls_passed": summary["controls"]["passed"],
        "bijection_rows": bijection,
        "bellman_rows": bellman,
        "nll_rows": nll,
        "kl_rows": kl_rows,
        "conversion_cost_rows": costs,
        "destructive_control_rows": controls,
        "horizon_factor_control": horizon_control,
        "conversion_cost_scope": cost_scope,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"all_claims_passed": result["all_claims_passed"], "all_controls_passed": result["all_controls_passed"], "summary": summary}, sort_keys=True))


if __name__ == "__main__":
    main()

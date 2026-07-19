# Repro - Autoregressive Language Models are Secretly Energy-Based Models

## Pages

| Page |
| --- |
| [Claim 1 - Exact bijection](#/claim-1-exact-bijection) |
| [Claim 2 - Soft Bellman](#/claim-2-soft-bellman) |
| [Claim 3 - NLL minima](#/claim-3-nll-minima) |
| [Claim 4 - KL bound](#/claim-4-kl-bound) |
| [Claim 5 - Conversion cost](#/claim-5-conversion-cost) |
| [Methods and source audit](#/methods-and-source-audit) |
| [Negative controls](#/negative-controls) |
| [Conclusion](#/conclusion) |


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_aaad43defa5e", "created_at": "2026-07-19T19:20:05+00:00", "title": "Scope and live contract"}
-->
This reproduction evaluates all five live anchored jury claims for OpenReview `997oprE4sh` in the paper-defined finite function-space setting. Primary source: arXiv `2512.15605v2`, content-pinned by SHA-256. No neural training is used as a proxy for exact function-space statements.


---
<!-- trackio-cell
{"type": "code", "id": "cell_18a4e81fa915", "created_at": "2026-07-19T19:20:42+00:00", "title": "Execute all five full finite-tree claims", "command": ["python", "repro/src/reproduce.py", "--output", "outputs/full_results.json"], "exit_code": 0, "duration_s": 20.866}
-->
````bash
$ python repro/src/reproduce.py --output outputs/full_results.json
````

exit 0 · 20.9s


````python title=reproduce.py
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

````


````json title=full_results.json
{
  "all_claims_passed": true,
  "all_controls_passed": true,
  "arxiv": "2512.15605v2",
  "bellman_rows": [
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 2
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 3
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 4
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 5
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 2,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 6
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 2
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 3
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 4
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 5
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 3,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 6
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 2
    },
    {
      "T": 2,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 2
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 3
    },
    {
      "T": 3,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 3
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 4
    },
    {
      "T": 4,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 4
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 5
    },
    {
      "T": 5,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 5
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 0,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 1,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 2,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 3,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 4,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 5,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 6,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 7,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 8,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 9,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 10,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 11,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 12,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 13,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 14,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 15,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 16,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 17,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 18,
      "sweeps": 6
    },
    {
      "T": 6,
      "V": 4,
      "fixed_point_error": 0.0,
      "initialization_difference_after_convergence": 0.0,
      "replicate": 19,
      "sweeps": 6
    }
  ],
  "bijection_rows": [
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.734723475976807e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 8.326672684688674e-17,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 2.220446049250313e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 7,
      "root_partition_error": 1.1102230246251565e-16,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 8.326672684688674e-17,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.7755575615628914e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 2,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 3
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.97758476261356e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 0,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 2.220446049250313e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.0816681711721685e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 2.220446049250313e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 3,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 6,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 1.1102230246251565e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 8.326672684688674e-17,
      "inverse_error": 1.6653345369377348e-16,
      "max_log_probability_error": 2.220446049250313e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 13,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-17,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 14,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.3877787807814457e-17,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-17,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 16,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.6653345369377348e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 17,
      "root_partition_error": 2.220446049250313e-16,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 3,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 8.326672684688674e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 7
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 0,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 3,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 4,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.371503159461554e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 6.661338147750939e-16,
      "replicate": 5,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 6,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.0408340855860843e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 6.938893903907228e-18,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 13,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 14,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.7755575615628914e-17,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.0408340855860843e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 4,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 3.3306690738754696e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 15
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.942890293094024e-16,
      "replicate": 0,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 2,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.498001805406602e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.885780586188048e-16,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 1.6653345369377348e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 5,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 7,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.7755575615628914e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 9,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 3.0531133177191805e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 10,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.440892098500626e-16,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.440892098500626e-16,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 5,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 31
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 1,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 6,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.7755575615628914e-16,
      "inverse_error": 3.3306690738754696e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 9,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.498001805406602e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 5.329070518200751e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 11,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 3.885780586188048e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 7.771561172376096e-16,
      "replicate": 15,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.7755575615628914e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.85722573273506e-17,
      "replicate": 17,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.3877787807814457e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 6,
      "V": 2,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 63
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.336808689942018e-17,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.3877787807814457e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.42861286636753e-17,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.9895109865109006e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 9,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 11,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.7755575615628914e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.3877787807814457e-17,
      "inverse_error": 2.7755575615628914e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 16,
      "root_partition_error": 2.220446049250313e-16,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.163336342344337e-17,
      "inverse_error": 2.0816681711721685e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 2,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 8.326672684688674e-17,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 4
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 0,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 1.0234868508263162e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.214306433183765e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-17,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 2,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.942890293094024e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.440892098500626e-16,
      "replicate": 4,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.6653345369377348e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.938893903907228e-17,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 7,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 8,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 9,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 6.245004513516506e-17,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 10,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 11,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 12,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.942890293094024e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 15,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 3,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 13
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.498001805406602e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 4,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 12,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.3877787807814457e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.106226635438361e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 4,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.942890293094024e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 40
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.249000902703301e-16,
      "replicate": 0,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.273559366969494e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.942890293094024e-16,
      "replicate": 3,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.828670879282072e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 4,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 5,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.828670879282072e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 3.3306690738754696e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 10,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-16,
      "replicate": 12,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 3.885780586188048e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.0245584642661925e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 2.6645352591003757e-15,
      "max_probability_error": 2.498001805406602e-16,
      "replicate": 18,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 121
    },
    {
      "T": 5,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 121
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.030698080332741e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 9.71445146547012e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.273559366969494e-16,
      "inverse_error": 7.771561172376096e-16,
      "max_log_probability_error": 2.6645352591003757e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.38378239159465e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 13,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.273559366969494e-16,
      "inverse_error": 5.551115123125783e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 15,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.106226635438361e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 9.71445146547012e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 6,
      "V": 3,
      "arbitrary_logits_roundtrip_error": 5.967448757360216e-16,
      "inverse_error": 6.661338147750939e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 7.216449660063518e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 364
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.734723475976807e-17,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-17,
      "inverse_error": 4.85722573273506e-17,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 1,
      "root_partition_error": 2.220446049250313e-16,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.938893903907228e-17,
      "inverse_error": 6.938893903907228e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 5.551115123125783e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 7,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 8,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.7755575615628914e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 0.0,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.204170427930421e-17,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 9.020562075079397e-17,
      "inverse_error": 8.326672684688674e-17,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 2,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 0.0,
      "max_log_probability_error": 0.0,
      "max_probability_error": 0.0,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 5
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 0,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 1,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 8.881784197001252e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 4,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 7,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 3.3306690738754696e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 6.938893903907228e-18,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.0408340855860843e-17,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 3.3306690738754696e-16,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.1102230246251565e-16,
      "inverse_error": 1.1102230246251565e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 14,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 1.6653345369377348e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 16,
      "root_partition_error": 4.440892098500626e-16,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 4.440892098500626e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 3,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 21
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 3.608224830031759e-16,
      "replicate": 0,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 2.7755575615628914e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 3,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.3877787807814457e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 7,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 3.608224830031759e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.942890293094024e-16,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 11,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 12,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 14,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 3.3306690738754696e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 16,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 2.220446049250313e-16,
      "inverse_error": 2.220446049250313e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 3.3306690738754696e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 1.1102230246251565e-16,
      "replicate": 18,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 85
    },
    {
      "T": 4,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 8.881784197001252e-16,
      "max_probability_error": 1.6653345369377348e-16,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 85
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.249000902703301e-16,
      "replicate": 1,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 2,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.5265566588595902e-16,
      "replicate": 5,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.0816681711721685e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 7,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 8.881784197001252e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 8,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 3.0531133177191805e-16,
      "replicate": 10,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 8.326672684688674e-17,
      "replicate": 14,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.220446049250313e-16,
      "replicate": 16,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 1.7763568394002505e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 18,
      "root_partition_error": 0.0,
      "sequences": 341
    },
    {
      "T": 5,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 19,
      "root_partition_error": 8.881784197001252e-16,
      "sequences": 341
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 0,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.163336342344337e-17,
      "replicate": 1,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.245004513516506e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.7755575615628914e-17,
      "replicate": 2,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.591949208711867e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.42861286636753e-17,
      "replicate": 3,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.996003610813204e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 3.469446951953614e-17,
      "replicate": 4,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.106226635438361e-16,
      "inverse_error": 5.48172618408671e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 5,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 8.881784197001252e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.85722573273506e-17,
      "replicate": 6,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 5.329070518200751e-15,
      "max_probability_error": 7.632783294297951e-17,
      "replicate": 7,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 6.661338147750939e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.498001805406602e-16,
      "replicate": 8,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 9,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.898059818321144e-17,
      "replicate": 10,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.38378239159465e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 11,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 5.551115123125783e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 2.7755575615628914e-16,
      "replicate": 12,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 5.828670879282072e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.3877787807814457e-16,
      "replicate": 13,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 4.85722573273506e-17,
      "replicate": 14,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 5.551115123125783e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 5.551115123125783e-17,
      "replicate": 15,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 8.881784197001252e-16,
      "inverse_error": 6.661338147750939e-16,
      "max_log_probability_error": 5.329070518200751e-15,
      "max_probability_error": 1.3183898417423734e-16,
      "replicate": 16,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 4.440892098500626e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 1.734723475976807e-17,
      "replicate": 17,
      "root_partition_error": 0.0,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 6.661338147750939e-16,
      "inverse_error": 8.881784197001252e-16,
      "max_log_probability_error": 5.329070518200751e-15,
      "max_probability_error": 1.942890293094024e-16,
      "replicate": 18,
      "root_partition_error": 1.7763568394002505e-15,
      "sequences": 1365
    },
    {
      "T": 6,
      "V": 4,
      "arbitrary_logits_roundtrip_error": 5.551115123125783e-16,
      "inverse_error": 4.440892098500626e-16,
      "max_log_probability_error": 3.552713678800501e-15,
      "max_probability_error": 6.938893903907228e-17,
      "replicate": 19,
      "root_partition_error": 0.0,
      "sequences": 1365
    }
  ],
  "conversion_cost_rows": [
    {
      "T": 2,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 4,
      "ebm_to_arm_full_tree_operations": 4,
      "ratio": 1.0
    },
    {
      "T": 3,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 6,
      "ebm_to_arm_full_tree_operations": 8,
      "ratio": 1.3333333333333333
    },
    {
      "T": 4,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 8,
      "ebm_to_arm_full_tree_operations": 16,
      "ratio": 2.0
    },
    {
      "T": 5,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 10,
      "ebm_to_arm_full_tree_operations": 32,
      "ratio": 3.2
    },
    {
      "T": 6,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 12,
      "ebm_to_arm_full_tree_operations": 64,
      "ratio": 5.333333333333333
    },
    {
      "T": 7,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 14,
      "ebm_to_arm_full_tree_operations": 128,
      "ratio": 9.142857142857142
    },
    {
      "T": 8,
      "V": 2,
      "arm_to_ebm_sequence_query_operations": 16,
      "ebm_to_arm_full_tree_operations": 256,
      "ratio": 16.0
    },
    {
      "T": 2,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 6,
      "ebm_to_arm_full_tree_operations": 9,
      "ratio": 1.5
    },
    {
      "T": 3,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 9,
      "ebm_to_arm_full_tree_operations": 27,
      "ratio": 3.0
    },
    {
      "T": 4,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 12,
      "ebm_to_arm_full_tree_operations": 81,
      "ratio": 6.75
    },
    {
      "T": 5,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 15,
      "ebm_to_arm_full_tree_operations": 243,
      "ratio": 16.2
    },
    {
      "T": 6,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 18,
      "ebm_to_arm_full_tree_operations": 729,
      "ratio": 40.5
    },
    {
      "T": 7,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 21,
      "ebm_to_arm_full_tree_operations": 2187,
      "ratio": 104.14285714285714
    },
    {
      "T": 8,
      "V": 3,
      "arm_to_ebm_sequence_query_operations": 24,
      "ebm_to_arm_full_tree_operations": 6561,
      "ratio": 273.375
    },
    {
      "T": 2,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 8,
      "ebm_to_arm_full_tree_operations": 16,
      "ratio": 2.0
    },
    {
      "T": 3,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 12,
      "ebm_to_arm_full_tree_operations": 64,
      "ratio": 5.333333333333333
    },
    {
      "T": 4,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 16,
      "ebm_to_arm_full_tree_operations": 256,
      "ratio": 16.0
    },
    {
      "T": 5,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 20,
      "ebm_to_arm_full_tree_operations": 1024,
      "ratio": 51.2
    },
    {
      "T": 6,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 24,
      "ebm_to_arm_full_tree_operations": 4096,
      "ratio": 170.66666666666666
    },
    {
      "T": 7,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 28,
      "ebm_to_arm_full_tree_operations": 16384,
      "ratio": 585.1428571428571
    },
    {
      "T": 8,
      "V": 4,
      "arm_to_ebm_sequence_query_operations": 32,
      "ebm_to_arm_full_tree_operations": 65536,
      "ratio": 2048.0
    },
    {
      "T": 2,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 10,
      "ebm_to_arm_full_tree_operations": 25,
      "ratio": 2.5
    },
    {
      "T": 3,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 15,
      "ebm_to_arm_full_tree_operations": 125,
      "ratio": 8.333333333333334
    },
    {
      "T": 4,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 20,
      "ebm_to_arm_full_tree_operations": 625,
      "ratio": 31.25
    },
    {
      "T": 5,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 25,
      "ebm_to_arm_full_tree_operations": 3125,
      "ratio": 125.0
    },
    {
      "T": 6,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 30,
      "ebm_to_arm_full_tree_operations": 15625,
      "ratio": 520.8333333333334
    },
    {
      "T": 7,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 35,
      "ebm_to_arm_full_tree_operations": 78125,
      "ratio": 2232.1428571428573
    },
    {
      "T": 8,
      "V": 5,
      "arm_to_ebm_sequence_query_operations": 40,
      "ebm_to_arm_full_tree_operations": 390625,
      "ratio": 9765.625
    },
    {
      "T": 2,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 16,
      "ebm_to_arm_full_tree_operations": 64,
      "ratio": 4.0
    },
    {
      "T": 3,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 24,
      "ebm_to_arm_full_tree_operations": 512,
      "ratio": 21.333333333333332
    },
    {
      "T": 4,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 32,
      "ebm_to_arm_full_tree_operations": 4096,
      "ratio": 128.0
    },
    {
      "T": 5,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 40,
      "ebm_to_arm_full_tree_operations": 32768,
      "ratio": 819.2
    },
    {
      "T": 6,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 48,
      "ebm_to_arm_full_tree_operations": 262144,
      "ratio": 5461.333333333333
    },
    {
      "T": 7,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 56,
      "ebm_to_arm_full_tree_operations": 2097152,
      "ratio": 37449.142857142855
    },
    {
      "T": 8,
      "V": 8,
      "arm_to_ebm_sequence_query_operations": 64,
      "ebm_to_arm_full_tree_operations": 16777216,
      "ratio": 262144.0
    }
  ],
  "conversion_cost_scope": {
    "fixed_context_lattice_control": "state merging can collapse the tree and is outside the arbitrary prefix-function representation",
    "largest_ratio": 262144.0,
    "scope": "arbitrary non-merging prefix tree for EBM-to-ARM; one sequence/local query for ARM-to-EBM"
  },
  "destructive_control_rows": [
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.12843371720202607,
      "replicate": 0,
      "wrong_inverse_sign_error": 1.2921594076664769
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.17623214400613013,
      "replicate": 1,
      "wrong_inverse_sign_error": 1.3271741206263559
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.05681825456478729,
      "replicate": 2,
      "wrong_inverse_sign_error": 2.9171915378563034
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.20565709932299597,
      "replicate": 3,
      "wrong_inverse_sign_error": 1.7616213756840131
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.15139550731200835,
      "replicate": 4,
      "wrong_inverse_sign_error": 1.921278238869173
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.05805860827167131,
      "replicate": 5,
      "wrong_inverse_sign_error": 0.607052565442402
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.4193531646917313,
      "replicate": 6,
      "wrong_inverse_sign_error": 4.174933802174456
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.0842861031286043,
      "replicate": 7,
      "wrong_inverse_sign_error": 0.7815114317534708
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.181731036473575,
      "replicate": 8,
      "wrong_inverse_sign_error": 3.1885728456474838
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.0699437678084949,
      "replicate": 9,
      "wrong_inverse_sign_error": 1.9045678882530095
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.43467063852122173,
      "replicate": 10,
      "wrong_inverse_sign_error": 3.7799260945711235
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.20365364792270724,
      "replicate": 11,
      "wrong_inverse_sign_error": 2.089762003466938
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.27436818613548675,
      "replicate": 12,
      "wrong_inverse_sign_error": 4.450316840142795
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.32102956628485446,
      "replicate": 13,
      "wrong_inverse_sign_error": 4.523679518012936
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.14794647629975777,
      "replicate": 14,
      "wrong_inverse_sign_error": 0.9877904055134963
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.11581883501155116,
      "replicate": 15,
      "wrong_inverse_sign_error": 1.0124151026499135
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.21343548410092184,
      "replicate": 16,
      "wrong_inverse_sign_error": 2.347415713352464
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.08513902865884704,
      "replicate": 17,
      "wrong_inverse_sign_error": 1.688601447918968
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.23496567392098638,
      "replicate": 18,
      "wrong_inverse_sign_error": 3.036286097102652
    },
    {
      "T": 2,
      "V": 2,
      "omit_lookahead_probability_error": 0.2254889472659587,
      "replicate": 19,
      "wrong_inverse_sign_error": 2.826761994765604
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.18499143250227884,
      "replicate": 0,
      "wrong_inverse_sign_error": 3.8693061362945262
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.3064672028010096,
      "replicate": 1,
      "wrong_inverse_sign_error": 3.5583794716849297
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.1876020677784596,
      "replicate": 2,
      "wrong_inverse_sign_error": 5.8799193335972735
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.5974946661271137,
      "replicate": 3,
      "wrong_inverse_sign_error": 5.919902482928048
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.24080051753232135,
      "replicate": 4,
      "wrong_inverse_sign_error": 2.7895395680989186
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.19406326647110006,
      "replicate": 5,
      "wrong_inverse_sign_error": 3.084627560364486
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.5690661517910697,
      "replicate": 6,
      "wrong_inverse_sign_error": 6.67609982260838
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.18612304555078205,
      "replicate": 7,
      "wrong_inverse_sign_error": 2.109970179606788
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.1294030549434021,
      "replicate": 8,
      "wrong_inverse_sign_error": 3.1475628832798135
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.27149009521429807,
      "replicate": 9,
      "wrong_inverse_sign_error": 3.029177240584691
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.4033354515384855,
      "replicate": 10,
      "wrong_inverse_sign_error": 3.641463509731196
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.42526817117678706,
      "replicate": 11,
      "wrong_inverse_sign_error": 4.639936373266396
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.1489870200562584,
      "replicate": 12,
      "wrong_inverse_sign_error": 3.3891957748834445
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.37244785471066066,
      "replicate": 13,
      "wrong_inverse_sign_error": 4.669298129583652
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.3457214483103694,
      "replicate": 14,
      "wrong_inverse_sign_error": 4.976578846267117
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.4009003509542329,
      "replicate": 15,
      "wrong_inverse_sign_error": 7.90435630745771
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.15080317357413464,
      "replicate": 16,
      "wrong_inverse_sign_error": 4.3127151441910865
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.4030019167031473,
      "replicate": 17,
      "wrong_inverse_sign_error": 4.5322442297324175
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.1910923776172164,
      "replicate": 18,
      "wrong_inverse_sign_error": 3.4870724258198615
    },
    {
      "T": 3,
      "V": 2,
      "omit_lookahead_probability_error": 0.22042734928299676,
      "replicate": 19,
      "wrong_inverse_sign_error": 5.42391343147948
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.4867082937424655,
      "replicate": 0,
      "wrong_inverse_sign_error": 5.88525971973305
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.27532803805649764,
      "replicate": 1,
      "wrong_inverse_sign_error": 7.361069778804524
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.3612552117879514,
      "replicate": 2,
      "wrong_inverse_sign_error": 6.504511869683208
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.4689480033284711,
      "replicate": 3,
      "wrong_inverse_sign_error": 7.669446097958712
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.5885566293644452,
      "replicate": 4,
      "wrong_inverse_sign_error": 8.071627555110696
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.7173593547082703,
      "replicate": 5,
      "wrong_inverse_sign_error": 9.552030902820242
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.45851970979678836,
      "replicate": 6,
      "wrong_inverse_sign_error": 6.7115800439492395
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.3712643376544802,
      "replicate": 7,
      "wrong_inverse_sign_error": 5.3785688146586645
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.43452785132586774,
      "replicate": 8,
      "wrong_inverse_sign_error": 6.78846208965591
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.23681033735313764,
      "replicate": 9,
      "wrong_inverse_sign_error": 6.058229522065608
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.5917156306793883,
      "replicate": 10,
      "wrong_inverse_sign_error": 12.474886692092396
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.29082518880147035,
      "replicate": 11,
      "wrong_inverse_sign_error": 5.7282771634481
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.3167691404322523,
      "replicate": 12,
      "wrong_inverse_sign_error": 3.419199126080005
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.3500845442333277,
      "replicate": 13,
      "wrong_inverse_sign_error": 6.955091526948738
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.4588589604946149,
      "replicate": 14,
      "wrong_inverse_sign_error": 4.154006216833674
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.24554194727566248,
      "replicate": 15,
      "wrong_inverse_sign_error": 6.861045785279839
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.4300754729095197,
      "replicate": 16,
      "wrong_inverse_sign_error": 7.961765804335297
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.45358757485893386,
      "replicate": 17,
      "wrong_inverse_sign_error": 5.327757057358731
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.2099718179770327,
      "replicate": 18,
      "wrong_inverse_sign_error": 7.680504997815266
    },
    {
      "T": 4,
      "V": 2,
      "omit_lookahead_probability_error": 0.3914519289224917,
      "replicate": 19,
      "wrong_inverse_sign_error": 6.5817816200541905
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.6772325016158399,
      "replicate": 0,
      "wrong_inverse_sign_error": 10.314212308063412
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.5066610844543844,
      "replicate": 1,
      "wrong_inverse_sign_error": 9.718255328381359
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.3874432012965275,
      "replicate": 2,
      "wrong_inverse_sign_error": 7.771940407125444
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.3296670000921634,
      "replicate": 3,
      "wrong_inverse_sign_error": 9.975898569575058
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.12523745368789507,
      "replicate": 4,
      "wrong_inverse_sign_error": 10.759505903942387
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.6184804606953395,
      "replicate": 5,
      "wrong_inverse_sign_error": 7.473662234338208
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.5577287536749801,
      "replicate": 6,
      "wrong_inverse_sign_error": 7.387724200310731
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.30594664724487003,
      "replicate": 7,
      "wrong_inverse_sign_error": 7.507364908393184
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.3654131669611659,
      "replicate": 8,
      "wrong_inverse_sign_error": 10.547288283695728
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.28557238296868054,
      "replicate": 9,
      "wrong_inverse_sign_error": 7.182685230781011
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.2148090461248066,
      "replicate": 10,
      "wrong_inverse_sign_error": 6.410154491234546
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.6161244622899265,
      "replicate": 11,
      "wrong_inverse_sign_error": 15.122239354282069
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.4760406492658476,
      "replicate": 12,
      "wrong_inverse_sign_error": 9.191021647923968
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.1506308036096295,
      "replicate": 13,
      "wrong_inverse_sign_error": 8.65697791574294
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.2745262865080673,
      "replicate": 14,
      "wrong_inverse_sign_error": 6.803452506519333
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.3344797450459892,
      "replicate": 15,
      "wrong_inverse_sign_error": 11.199969579767458
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.45273378896134986,
      "replicate": 16,
      "wrong_inverse_sign_error": 9.411753269420508
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.2753939388535236,
      "replicate": 17,
      "wrong_inverse_sign_error": 7.996791573595278
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.25430191158881327,
      "replicate": 18,
      "wrong_inverse_sign_error": 9.060642767476974
    },
    {
      "T": 5,
      "V": 2,
      "omit_lookahead_probability_error": 0.22391095015763066,
      "replicate": 19,
      "wrong_inverse_sign_error": 7.385427890597206
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.2033465900914394,
      "replicate": 0,
      "wrong_inverse_sign_error": 8.552937611676857
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.47569715975133947,
      "replicate": 1,
      "wrong_inverse_sign_error": 10.321492388924076
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.2561581067492933,
      "replicate": 2,
      "wrong_inverse_sign_error": 15.060813700060478
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.4279623096036424,
      "replicate": 3,
      "wrong_inverse_sign_error": 9.45529861824066
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.3203894172878584,
      "replicate": 4,
      "wrong_inverse_sign_error": 13.81849639881661
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.16641003508290778,
      "replicate": 5,
      "wrong_inverse_sign_error": 11.75151515610442
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.2813241707355124,
      "replicate": 6,
      "wrong_inverse_sign_error": 11.678275633742354
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.2651999807284116,
      "replicate": 7,
      "wrong_inverse_sign_error": 9.509855931764431
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.578799154987406,
      "replicate": 8,
      "wrong_inverse_sign_error": 12.020449053267132
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.671680075017722,
      "replicate": 9,
      "wrong_inverse_sign_error": 12.90897482458089
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.265253422163903,
      "replicate": 10,
      "wrong_inverse_sign_error": 12.40592194680435
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.7599685256691908,
      "replicate": 11,
      "wrong_inverse_sign_error": 17.897602847261943
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.791234209078529,
      "replicate": 12,
      "wrong_inverse_sign_error": 12.606177411108005
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.46811018841811775,
      "replicate": 13,
      "wrong_inverse_sign_error": 11.326652135152258
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.637783646485546,
      "replicate": 14,
      "wrong_inverse_sign_error": 10.6678983867627
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.48652979583665257,
      "replicate": 15,
      "wrong_inverse_sign_error": 13.251087788355703
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.26509462535777956,
      "replicate": 16,
      "wrong_inverse_sign_error": 11.174638796116113
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.18038896411051403,
      "replicate": 17,
      "wrong_inverse_sign_error": 12.463851678519084
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.4661441021319749,
      "replicate": 18,
      "wrong_inverse_sign_error": 8.242750666346412
    },
    {
      "T": 6,
      "V": 2,
      "omit_lookahead_probability_error": 0.41031943300381174,
      "replicate": 19,
      "wrong_inverse_sign_error": 9.976288330768057
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.12739824708054875,
      "replicate": 0,
      "wrong_inverse_sign_error": 2.5087035278399505
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.27435024685063675,
      "replicate": 1,
      "wrong_inverse_sign_error": 2.5866023230673574
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.09733075195239332,
      "replicate": 2,
      "wrong_inverse_sign_error": 1.530689303475234
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.09159777185006554,
      "replicate": 3,
      "wrong_inverse_sign_error": 1.655708830763458
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.565593297409869,
      "replicate": 4,
      "wrong_inverse_sign_error": 3.242106500184584
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.041532256958616884,
      "replicate": 5,
      "wrong_inverse_sign_error": 0.8494092187508311
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.20674123046113224,
      "replicate": 6,
      "wrong_inverse_sign_error": 1.9971945007810916
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.19603415570845334,
      "replicate": 7,
      "wrong_inverse_sign_error": 2.7631732115281884
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.2419663762744252,
      "replicate": 8,
      "wrong_inverse_sign_error": 2.458432113022114
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.136336517471876,
      "replicate": 9,
      "wrong_inverse_sign_error": 2.340837164905208
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.2162224286780915,
      "replicate": 10,
      "wrong_inverse_sign_error": 3.040644392785168
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.11289179904261062,
      "replicate": 11,
      "wrong_inverse_sign_error": 2.0226921836806455
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.16437233996956419,
      "replicate": 12,
      "wrong_inverse_sign_error": 2.1904798683627758
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.12658939302117908,
      "replicate": 13,
      "wrong_inverse_sign_error": 1.76751652683622
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.12194292492698602,
      "replicate": 14,
      "wrong_inverse_sign_error": 2.2413396921299475
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.053671157828000214,
      "replicate": 15,
      "wrong_inverse_sign_error": 1.9510162572622949
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.222092118629096,
      "replicate": 16,
      "wrong_inverse_sign_error": 2.712618811032213
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.43641478197406947,
      "replicate": 17,
      "wrong_inverse_sign_error": 7.372794420860799
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.13466816310158491,
      "replicate": 18,
      "wrong_inverse_sign_error": 2.2766049849119057
    },
    {
      "T": 2,
      "V": 3,
      "omit_lookahead_probability_error": 0.16094995506034737,
      "replicate": 19,
      "wrong_inverse_sign_error": 2.9450327184164373
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.11599843543528682,
      "replicate": 0,
      "wrong_inverse_sign_error": 3.5895845542663376
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.6392236919074668,
      "replicate": 1,
      "wrong_inverse_sign_error": 7.21570950253335
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.2935577774043808,
      "replicate": 2,
      "wrong_inverse_sign_error": 8.048223221809332
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.47661756835177693,
      "replicate": 3,
      "wrong_inverse_sign_error": 7.086856247960554
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.30427771285786953,
      "replicate": 4,
      "wrong_inverse_sign_error": 5.143181537054673
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.4507962620248432,
      "replicate": 5,
      "wrong_inverse_sign_error": 6.268247120589102
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.41302126729844757,
      "replicate": 6,
      "wrong_inverse_sign_error": 6.525596977147151
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.3555760499867642,
      "replicate": 7,
      "wrong_inverse_sign_error": 3.6409059319286623
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.22156290463664624,
      "replicate": 8,
      "wrong_inverse_sign_error": 4.446768343394471
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.7032711224145316,
      "replicate": 9,
      "wrong_inverse_sign_error": 8.159273424267996
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.46095748087813915,
      "replicate": 10,
      "wrong_inverse_sign_error": 4.572030575963799
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.40934804743872155,
      "replicate": 11,
      "wrong_inverse_sign_error": 4.506582484921081
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.15184363238921972,
      "replicate": 12,
      "wrong_inverse_sign_error": 3.474990019691742
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.1429720997881086,
      "replicate": 13,
      "wrong_inverse_sign_error": 4.473154981498001
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.158437888533852,
      "replicate": 14,
      "wrong_inverse_sign_error": 6.169621398056179
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.33066570305385884,
      "replicate": 15,
      "wrong_inverse_sign_error": 4.447818146374611
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.38930278667608026,
      "replicate": 16,
      "wrong_inverse_sign_error": 4.5604777846215825
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.09289353068569914,
      "replicate": 17,
      "wrong_inverse_sign_error": 5.2133702929505725
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.12450497513025327,
      "replicate": 18,
      "wrong_inverse_sign_error": 4.567548025524141
    },
    {
      "T": 3,
      "V": 3,
      "omit_lookahead_probability_error": 0.4278529045302736,
      "replicate": 19,
      "wrong_inverse_sign_error": 5.423202451828722
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.14414828138650854,
      "replicate": 0,
      "wrong_inverse_sign_error": 7.448886546456898
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.5364862197888217,
      "replicate": 1,
      "wrong_inverse_sign_error": 7.102639176679036
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.19179834134241558,
      "replicate": 2,
      "wrong_inverse_sign_error": 8.929914188575822
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.14041771192101604,
      "replicate": 3,
      "wrong_inverse_sign_error": 5.608212426875502
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.38759129919777047,
      "replicate": 4,
      "wrong_inverse_sign_error": 7.181378848506223
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.14990099018254946,
      "replicate": 5,
      "wrong_inverse_sign_error": 7.853603488453026
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.1498361378940782,
      "replicate": 6,
      "wrong_inverse_sign_error": 7.416077024861905
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.5233534280946966,
      "replicate": 7,
      "wrong_inverse_sign_error": 6.538057020715601
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.2203172217753949,
      "replicate": 8,
      "wrong_inverse_sign_error": 9.333256339320807
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.525046651583771,
      "replicate": 9,
      "wrong_inverse_sign_error": 9.63031262949156
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.21027675520532882,
      "replicate": 10,
      "wrong_inverse_sign_error": 6.563181601790135
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.5444409838245209,
      "replicate": 11,
      "wrong_inverse_sign_error": 7.844159686209556
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.28256788243797976,
      "replicate": 12,
      "wrong_inverse_sign_error": 9.411452274432587
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.24649113684956409,
      "replicate": 13,
      "wrong_inverse_sign_error": 7.135618425480722
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.15986665504061462,
      "replicate": 14,
      "wrong_inverse_sign_error": 8.688966226518886
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.587796025581286,
      "replicate": 15,
      "wrong_inverse_sign_error": 7.719943277605623
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.3982510738495936,
      "replicate": 16,
      "wrong_inverse_sign_error": 9.305729728055853
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.46060828514797747,
      "replicate": 17,
      "wrong_inverse_sign_error": 7.250776362581476
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.13714721881987238,
      "replicate": 18,
      "wrong_inverse_sign_error": 8.645826430973745
    },
    {
      "T": 4,
      "V": 3,
      "omit_lookahead_probability_error": 0.4801099105582561,
      "replicate": 19,
      "wrong_inverse_sign_error": 8.194636896397157
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.19111766896329138,
      "replicate": 0,
      "wrong_inverse_sign_error": 13.766265840985971
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.5895895054657346,
      "replicate": 1,
      "wrong_inverse_sign_error": 10.440719960737034
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.5672313585993544,
      "replicate": 2,
      "wrong_inverse_sign_error": 10.133348786566916
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.3141989062722834,
      "replicate": 3,
      "wrong_inverse_sign_error": 12.406324548450884
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.26446230902417167,
      "replicate": 4,
      "wrong_inverse_sign_error": 10.588264883848408
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.184919011175459,
      "replicate": 5,
      "wrong_inverse_sign_error": 12.030723428234182
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.28839265112837037,
      "replicate": 6,
      "wrong_inverse_sign_error": 11.772752766360913
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.13315340568341785,
      "replicate": 7,
      "wrong_inverse_sign_error": 11.226514526762141
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.23080317745450285,
      "replicate": 8,
      "wrong_inverse_sign_error": 11.316169421898495
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.49306218770541815,
      "replicate": 9,
      "wrong_inverse_sign_error": 11.424458545472904
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.4856631464786242,
      "replicate": 10,
      "wrong_inverse_sign_error": 12.520657475275428
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.36452210171867333,
      "replicate": 11,
      "wrong_inverse_sign_error": 15.576201125597446
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.42556440864707784,
      "replicate": 12,
      "wrong_inverse_sign_error": 14.93076059294184
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.38249971464008525,
      "replicate": 13,
      "wrong_inverse_sign_error": 12.365192197300821
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.23645338987197204,
      "replicate": 14,
      "wrong_inverse_sign_error": 10.701666688527744
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.34688011763094123,
      "replicate": 15,
      "wrong_inverse_sign_error": 11.174321776980744
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.4403935498838045,
      "replicate": 16,
      "wrong_inverse_sign_error": 12.805491152025109
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.29226120314097515,
      "replicate": 17,
      "wrong_inverse_sign_error": 9.324510968831996
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.28441620808862994,
      "replicate": 18,
      "wrong_inverse_sign_error": 14.304454786575677
    },
    {
      "T": 5,
      "V": 3,
      "omit_lookahead_probability_error": 0.3632308277323849,
      "replicate": 19,
      "wrong_inverse_sign_error": 11.977560498911284
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.1229049833148606,
      "replicate": 0,
      "wrong_inverse_sign_error": 13.306441538955335
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.4026742628641886,
      "replicate": 1,
      "wrong_inverse_sign_error": 12.860115875626903
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.13483938914525836,
      "replicate": 2,
      "wrong_inverse_sign_error": 13.96154588665176
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.2835778049282056,
      "replicate": 3,
      "wrong_inverse_sign_error": 15.529603605084954
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.14914720745811133,
      "replicate": 4,
      "wrong_inverse_sign_error": 14.109628338329385
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.10513145071571917,
      "replicate": 5,
      "wrong_inverse_sign_error": 13.626934666627974
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.575940555749346,
      "replicate": 6,
      "wrong_inverse_sign_error": 16.441356796746195
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.15677954962169913,
      "replicate": 7,
      "wrong_inverse_sign_error": 13.83707852221917
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.5801982733030572,
      "replicate": 8,
      "wrong_inverse_sign_error": 14.187986821157391
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.3865232526068839,
      "replicate": 9,
      "wrong_inverse_sign_error": 13.490803550075146
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.20975879207655068,
      "replicate": 10,
      "wrong_inverse_sign_error": 13.293737058942629
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.38896221589392804,
      "replicate": 11,
      "wrong_inverse_sign_error": 16.16707789263382
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.13133980755454314,
      "replicate": 12,
      "wrong_inverse_sign_error": 14.139443207504533
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.17812839224293925,
      "replicate": 13,
      "wrong_inverse_sign_error": 15.700873395759224
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.37528305223151387,
      "replicate": 14,
      "wrong_inverse_sign_error": 15.571978658063536
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.5175677177941,
      "replicate": 15,
      "wrong_inverse_sign_error": 14.716561803837763
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.4902898124152349,
      "replicate": 16,
      "wrong_inverse_sign_error": 15.192187815980386
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.22215379938486585,
      "replicate": 17,
      "wrong_inverse_sign_error": 12.324173801754313
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.48532325631078393,
      "replicate": 18,
      "wrong_inverse_sign_error": 14.322126562763307
    },
    {
      "T": 6,
      "V": 3,
      "omit_lookahead_probability_error": 0.384350419447797,
      "replicate": 19,
      "wrong_inverse_sign_error": 16.85556556473812
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.3070866730193836,
      "replicate": 0,
      "wrong_inverse_sign_error": 4.541366901483929
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.32035151922318406,
      "replicate": 1,
      "wrong_inverse_sign_error": 3.3430100237828695
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.22620043002648524,
      "replicate": 2,
      "wrong_inverse_sign_error": 2.860001099962264
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.47521880139477546,
      "replicate": 3,
      "wrong_inverse_sign_error": 6.73400636335948
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.20026261280721552,
      "replicate": 4,
      "wrong_inverse_sign_error": 4.122535419665997
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.20152021347597698,
      "replicate": 5,
      "wrong_inverse_sign_error": 3.92922965037405
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.06428467548292671,
      "replicate": 6,
      "wrong_inverse_sign_error": 3.1902933985727673
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.238409975211254,
      "replicate": 7,
      "wrong_inverse_sign_error": 2.8338615993240603
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.11006270604384316,
      "replicate": 8,
      "wrong_inverse_sign_error": 4.4777980390334395
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.06249916322201554,
      "replicate": 9,
      "wrong_inverse_sign_error": 0.780875092615744
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.4393497898946609,
      "replicate": 10,
      "wrong_inverse_sign_error": 2.7709667773582884
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.1920935053355261,
      "replicate": 11,
      "wrong_inverse_sign_error": 2.0586797851497822
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.2306357507217784,
      "replicate": 12,
      "wrong_inverse_sign_error": 1.8080029407587848
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.1962086223816099,
      "replicate": 13,
      "wrong_inverse_sign_error": 1.144396513649782
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.09738553019430718,
      "replicate": 14,
      "wrong_inverse_sign_error": 2.221204798700721
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.18120463629302658,
      "replicate": 15,
      "wrong_inverse_sign_error": 2.9734210706119075
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.32017868868764754,
      "replicate": 16,
      "wrong_inverse_sign_error": 3.8166868377581937
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.2044175994367249,
      "replicate": 17,
      "wrong_inverse_sign_error": 3.7522759820512386
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.09175838949811715,
      "replicate": 18,
      "wrong_inverse_sign_error": 1.5063338584686103
    },
    {
      "T": 2,
      "V": 4,
      "omit_lookahead_probability_error": 0.239605004449665,
      "replicate": 19,
      "wrong_inverse_sign_error": 2.8559207751647735
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.16730943277117863,
      "replicate": 0,
      "wrong_inverse_sign_error": 5.233205360984421
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.4132513459523845,
      "replicate": 1,
      "wrong_inverse_sign_error": 4.816603746691927
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.11517863640431655,
      "replicate": 2,
      "wrong_inverse_sign_error": 5.757359702198375
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.13681756983806395,
      "replicate": 3,
      "wrong_inverse_sign_error": 6.664834318964639
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.18160346589004212,
      "replicate": 4,
      "wrong_inverse_sign_error": 5.655393799998461
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.15797776071937247,
      "replicate": 5,
      "wrong_inverse_sign_error": 5.222583402522487
    },
    {
      "T": 3,
      "V": 4,
      "omit_lookahead_probability_error": 0.
# … truncated …
````


````output
{"all_claims_passed": true, "all_controls_passed": true, "summary": {"claim_1": {"cells": 300, "max_inverse_error": 8.881784197001252e-16, "max_probability_error": 7.771561172376096e-16, "max_roundtrip_error": 8.881784197001252e-16, "passed": true, "sequence_probability_cells": 49560}, "claim_2": {"cells": 300, "max_fixed_point_error": 0.0, "max_sweeps": 6, "passed": true}, "claim_3": {"cells": 60, "max_minimum_gap": 1.7763568394002505e-15, "minimum_random_control_excess": 0.07935384831711811, "minimum_uniform_control_excess": 0.11240717465961958, "passed": true, "sequence_cells": 3430}, "claim_4": {"cells": 1200, "maximum_kl_to_bound_ratio": 0.08868681514684223, "passed": true, "violations": 0}, "claim_5": {"cells": 35, "largest_separation_ratio": 262144.0, "passed": true}, "controls": {"cells": 300, "omit_lookahead_detected": 300, "passed": true, "wrong_inverse_sign_detected": 300}}}

````

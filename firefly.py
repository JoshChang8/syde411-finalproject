from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import math
import random

from env import CityEnvironment, Point
from params import FireflyParams, ObjectiveWeights
from fitness import evaluate_layout, _point_distance


def firefly_optimize(
    env: CityEnvironment,
    weights: ObjectiveWeights,
    params: FireflyParams,
    num_routers: int,
) -> Tuple[List[Point], List[Dict[str, float]], List[Dict[str, object]]]:
    """Run the Firefly Algorithm and return the best layout plus history and snapshots."""
    rng = random.Random(params.seed)
    population = [
        env.random_layout(rng.randint(params.min_routers, params.max_routers))
        for _ in range(params.population)
    ]
    evals = [evaluate_layout(layout, env, weights, params) for layout in population]
    scores = [e["fitness"] for e in evals]

    best_index = min(range(params.population), key=lambda idx: scores[idx])
    best_layout = population[best_index]
    best_score = scores[best_index]
    history: List[Dict[str, float]] = [
        {
            "iteration": 0,
            "best_fitness": best_score,
            "router_count": len(best_layout),
            "coverage_percent": evals[best_index]["coverage_percent"],
            "cost_penalty": evals[best_index]["cost_penalty"],
        }
    ]
    snapshots: List[Dict[str, object]] = [
        {
            "iteration": 0,
            "population": [list(map(tuple, layout)) for layout in population],
            "best_layout": list(map(tuple, best_layout)),
            "best_fitness": best_score,
            "router_count": len(best_layout),
            "coverage_percent": evals[best_index]["coverage_percent"],
        }
    ]

    for iteration in range(1, params.iterations + 1):
        decay_factor = iteration // max(1, params.decay_interval)
        current_alpha = params.alpha * (params.alpha_decay ** decay_factor)
        current_step = params.step_scale * (params.step_decay ** decay_factor)
        for i in range(params.population):
            for j in range(params.population):
                if scores[j] >= scores[i]:
                    continue  # only move towards brighter (better) fireflies
                # Ensure same length before measuring distance/move.
                if len(population[i]) != len(population[j]):
                    population[i] = _resize_layout(population[i], len(population[j]), env, rng)
                distance_ij = layout_distance(population[i], population[j])
                beta = params.beta0 * math.exp(-params.gamma * distance_ij * distance_ij)
                population[i] = _move_firefly(
                    population[i],
                    population[j],
                    beta=beta,
                    alpha=current_alpha,
                    step_scale=current_step,
                    rng=rng,
                    env=env,
                )
            population[i] = _mutate_router_count(population[i], params, env, rng)
            eval_i = evaluate_layout(population[i], env, weights, params)
            scores[i] = eval_i["fitness"]
            evals[i] = eval_i

        best_index = min(range(params.population), key=lambda idx: scores[idx])
        if scores[best_index] < best_score:
            best_score = scores[best_index]
            best_layout = population[best_index]
        best_eval = evals[best_index]
        history.append(
            {
                "iteration": iteration,
                "best_fitness": best_score,
                "router_count": len(best_layout),
                "coverage_percent": best_eval["coverage_percent"],
                "cost_penalty": best_eval["cost_penalty"],
            }
        )
        snapshots.append(
            {
                "iteration": iteration,
                "population": [list(map(tuple, layout)) for layout in population],
                "best_layout": list(map(tuple, best_layout)),
                "best_fitness": best_score,
                "router_count": len(best_layout),
                "coverage_percent": best_eval["coverage_percent"],
            }
        )

    return best_layout, history, snapshots


def _move_firefly(
    dimmer: Sequence[Point],
    brighter: Sequence[Point],
    *,
    beta: float,
    alpha: float,
    step_scale: float,
    rng: random.Random,
    env: CityEnvironment,
) -> List[Point]:
    """Move one firefly toward a brighter neighbor and add random exploration."""
    moved: List[Point] = []
    for (xi, yi), (xj, yj) in zip(dimmer, brighter):
        rand_x = (rng.random() - 0.5) * step_scale
        rand_y = (rng.random() - 0.5) * step_scale
        nx = xi + beta * (xj - xi) + alpha * rand_x
        ny = yi + beta * (yj - yi) + alpha * rand_y
        moved.append(env.clamp((nx, ny)))
    return moved


def layout_distance(a: Sequence[Point], b: Sequence[Point]) -> float:
    """Euclidean distance between two layouts, averaged per router."""
    if len(a) != len(b):
        raise ValueError("Layouts must have the same number of routers.")
    total = 0.0
    for (ax, ay), (bx, by) in zip(a, b):
        total += (ax - bx) ** 2 + (ay - by) ** 2
    return math.sqrt(total / len(a))


def _resize_layout(
    layout: Sequence[Point],
    target_len: int,
    env: CityEnvironment,
    rng: random.Random,
) -> List[Point]:
    """Adjust layout length to match a target size by trimming or adding."""
    current = list(layout)
    if target_len <= 0:
        return []
    if len(current) > target_len:
        current = rng.sample(current, target_len)
    elif len(current) < target_len:
        current.extend(
            (rng.uniform(0.0, env.width), rng.uniform(0.0, env.height))
            for _ in range(target_len - len(current))
        )
    return current


def _mutate_router_count(
    layout: Sequence[Point],
    params: FireflyParams,
    env: CityEnvironment,
    rng: random.Random,
) -> List[Point]:
    """Occasionally add or remove routers to explore variable counts."""
    current = list(layout)
    if len(current) < params.min_routers:
        current.extend(
            (rng.uniform(0.0, env.width), rng.uniform(0.0, env.height))
            for _ in range(params.min_routers - len(current))
        )
    elif len(current) > params.max_routers:
        current = rng.sample(current, params.max_routers)
    else:
        # Small chance to add or remove within bounds.
        if rng.random() < 0.2 and len(current) < params.max_routers:
            current.append((rng.uniform(0.0, env.width), rng.uniform(0.0, env.height)))
        if rng.random() < 0.2 and len(current) > params.min_routers:
            drop_idx = rng.randrange(len(current))
            current.pop(drop_idx)
    return current

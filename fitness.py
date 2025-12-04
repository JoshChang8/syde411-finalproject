from __future__ import annotations

from typing import Dict, Sequence
import math

from env import CityEnvironment, Point
from params import FireflyParams, ObjectiveWeights


def evaluate_layout(
    layout: Sequence[Point],
    env: CityEnvironment,
    weights: ObjectiveWeights,
    params: FireflyParams,
) -> Dict[str, float]:
    """Compute the weighted fitness plus individual penalty terms."""
    if not layout:
        return {
            "fitness": float("inf"),
            "coverage_penalty": 1.0,
            "connectivity_penalty": 1.0,
            "cost_penalty": 1.0,
        }

    coverage_penalty = _coverage_penalty(layout, env)
    # Normalize connectivity so the weighted term stays within 0-1 scale.
    connectivity_raw = _connectivity_penalty(layout, env)
    connectivity_cap = 5.0  # cap on sqrt(disconnected) before clamping
    connectivity_penalty = min(1.0, connectivity_raw / connectivity_cap)
    min_distance_penalty = _min_distance_penalty(layout, params)
    obstruction_penalty = _obstruction_penalty(layout, env)
    cost_min = params.cost_min_routers if params.cost_min_routers is not None else params.min_routers
    cost_max = params.cost_max_routers if params.cost_max_routers is not None else params.max_routers
    cost_penalty = _cost_penalty(layout, cost_min, cost_max)

    fitness = (
        weights.coverage * coverage_penalty
        + weights.connectivity * connectivity_penalty
        + weights.min_distance * min_distance_penalty
        + weights.obstruction * obstruction_penalty
        + weights.cost * cost_penalty
    )
    return {
        "fitness": fitness,
        "coverage_penalty": coverage_penalty,
        "connectivity_penalty": connectivity_penalty,
        "min_distance_penalty": min_distance_penalty,
        "obstruction_penalty": obstruction_penalty,
        "cost_penalty": cost_penalty,
        "coverage_percent": (1.0 - coverage_penalty) * 100.0,
        "router_count": len(layout),
    }


def _coverage_penalty(layout: Sequence[Point], env: CityEnvironment) -> float:
    """Fraction of grid cells that remain uncovered."""
    uncovered = 0
    for (gx, gy), obstruction in env.grid_points:
        effective_radius = env.lora_radius * (1.0 - env.obstruction_effect * obstruction)
        effective_radius = max(0.0, effective_radius)
        if not _covered((gx, gy), layout, effective_radius):
            uncovered += 1
    return uncovered / max(1, len(env.grid_points))


def _connectivity_penalty(layout: Sequence[Point], env: CityEnvironment) -> float:
    """Smoothed penalty for disconnected components (sqrt of extra components)."""
    if len(layout) <= 1:
        return 1.0 if len(layout) == 0 else 0.0

    visited = set()
    components = 0

    for idx in range(len(layout)):
        if idx in visited:
            continue
        components += 1
        stack = [idx]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            for neighbor in range(len(layout)):
                if neighbor in visited:
                    continue
                if _point_distance(layout[current], layout[neighbor]) <= env.lora_radius:
                    stack.append(neighbor)
    disconnected = max(0, components - 1)
    return math.sqrt(disconnected)


def _min_distance_penalty(layout: Sequence[Point], params: FireflyParams) -> float:
    """Penalty when routers are closer than desired minimum separation."""
    if len(layout) <= 1:
        return 0.0
    thresh = params.min_separation
    penalty = 0.0
    count = 0
    for i in range(len(layout)):
        for j in range(i + 1, len(layout)):
            d = _point_distance(layout[i], layout[j])
            if d < thresh:
                shortfall = (thresh - d) / thresh
                penalty += shortfall * shortfall  # square to punish tight clustering
            count += 1
    return penalty / max(1, count)


def _obstruction_penalty(layout: Sequence[Point], env: CityEnvironment) -> float:
    """Average obstruction at router locations."""
    if not layout:
        return 0.0
    total = sum(env.obstruction_at(point) for point in layout)
    return total / len(layout)


def _cost_penalty(layout: Sequence[Point], min_routers: int, max_routers: int) -> float:
    """Penalty grows with router count relative to allowed range."""
    span = max(1, max_routers - min_routers)
    return max(0.0, (len(layout) - min_routers) / span)


# --- helpers shared with optimizer ---

def _point_distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _covered(grid_point: Point, layout: Sequence[Point], radius: float) -> bool:
    return any(_point_distance(grid_point, router) <= radius for router in layout)

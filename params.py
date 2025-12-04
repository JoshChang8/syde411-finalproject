from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ObjectiveWeights:
    coverage: float = 0.75
    connectivity: float = 0.30
    min_distance: float = 0.30
    obstruction: float = 0.05
    cost: float = 0.0


@dataclass
class FireflyParams:
    population: int = 40
    iterations: int = 100
    alpha: float = 0.40  # random walk scale (initial)
    beta0: float = 0.9   # attractiveness at r = 0
    gamma: float = 0.4   # light absorption (larger -> shorter range attraction)
    step_scale: float = 1.4
    seed: int | None = 7
    min_routers: int = 10
    max_routers: int = 20
    cost_min_routers: int | None = None  # optional separate span for cost penalty
    cost_max_routers: int | None = None
    min_separation: float = 4.0  # desired minimum spacing between routers
    alpha_decay: float = 0.98    # decay per interval
    step_decay: float = 0.98
    decay_interval: int = 10

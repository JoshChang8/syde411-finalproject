"""Entry point for the Firefly-based LoRa router optimizer."""
from __future__ import annotations

import argparse
import os
from dataclasses import replace
from typing import List
import time

from env import CityEnvironment
from params import FireflyParams, ObjectiveWeights
from firefly import firefly_optimize
from fitness import evaluate_layout
from plots import (
    plot_best_layouts_overview,
    plot_convergence,
    plot_coverage,
    plot_layout,
    plot_population_pca,
    plot_snapshots,
    plot_sweep_summary,
    plot_router_cost,
    plot_obstruction_map,
)


def build_obstruction_map(size: int) -> List[List[float]]:
    obstruction_map = [[0.15 for _ in range(size)] for _ in range(size)]  # base low obstruction

    def fill_rect(x0: int, x1: int, y0: int, y1: int, value: float) -> None:
        for y in range(y0, y1):
            for x in range(x0, x1):
                obstruction_map[y][x] = value

    # Parks (very low obstruction)
    fill_rect(4, 9, 4, 9, 0.02)     # central park
    fill_rect(18, 24, 2, 7, 0.05)  # north-east park

    # Dense building blocks (high obstruction)
    fill_rect(0, 5, 18, 24, 0.65)    # south-west towers (orange)
    fill_rect(10, 16, 15, 22, 0.55)  # south-central high rises (light orange)
    fill_rect(16, 22, 10, 15, 0.45)  # east mid-rise (yellow-orange)
    fill_rect(6, 10, 18, 24, 0.55)   # south strip

    # A diagonal “avenue” with moderate obstruction
    for i in range(size):
        band = [i, min(size - 1, i + 1)]
        for x in band:
            obstruction_map[i][x] = 0.4

    # One small red “hot spot”
    fill_rect(20, 23, 20, 23, 0.9)
    return obstruction_map


def run_demo(mode: str = "variable") -> None:
    size = 25
    obstruction_map = build_obstruction_map(size)

    env = CityEnvironment(
        width=size,
        height=size,
        lora_radius=5.0,
        obstruction=obstruction_map,
        obstruction_effect=0.6,
    )
    weights = ObjectiveWeights()
    weights_sweep = weights
    base_params = FireflyParams(iterations=100, population=40, seed=3, min_routers=10, max_routers=20)
    # Save obstruction map for reference.
    plot_obstruction_map(env, path="obstruction_map.png")

    if mode == "variable":
        params = base_params
        best_layout, history, snapshots = firefly_optimize(
            env=env,
            weights=weights,
            params=params,
            num_routers=params.min_routers,
        )

        print("Firefly optimization complete (variable router count).")
        print(f"  Best fitness: {history[-1]['best_fitness']:.4f}")
        print("  Router locations (x, y):")
        for idx, (x, y) in enumerate(best_layout):
            print(f"    Router {idx + 1:02d}: ({x:5.2f}, {y:5.2f})")

        print("\nIteration summary (sampled):")
        for entry in history[:: max(1, len(history) // 10) ]:
            print(
                f"  iter {entry['iteration']:3d}: "
                f"fitness {entry['best_fitness']:.4f}, "
                f"routers {entry['router_count']}, "
                f"coverage {entry['coverage_percent']:.1f}%, "
                f"cost_penalty {entry['cost_penalty']:.3f}"
            )

        plot_convergence(history, path="convergence.png")
        plot_layout(env, best_layout, path="layout.png")
        plot_snapshots(env, snapshots, output_dir="snapshots")
        plot_router_cost(history, path="router_cost.png")
        plot_coverage(history, path="coverage.png")
        plot_best_layouts_overview(env, snapshots, iterations_to_show=[1, 50, 100], path="layout_overview.png")
        plot_population_pca(snapshots, params, iterations_to_show=[1, 50, 100], path="snapshots_pca.png")
        print("\nSaved figures: convergence.png, layout.png, router_cost.png, coverage.png, "
              "layout_overview.png, snapshots_pca.png, snapshots/snapshot_XXX.png")

    elif mode == "sweep":
        print("Running fixed router-count sweep (100 iterations each, routers 10..20) with 5 restarts per count...")
        sweep_dir = "sweep_outputs"
        os.makedirs(sweep_dir, exist_ok=True)
        sweep_counts: List[int] = []
        sweep_fitness: List[float] = []
        sweep_coverage: List[float] = []
        sweep_start = time.time()
        for count in range(10, 21):
            params = replace(
                base_params,
                min_routers=count,
                max_routers=count,
                cost_min_routers=base_params.min_routers,
                cost_max_routers=base_params.max_routers,
            )
            # Run multiple random restarts and keep the best result.
            best_layout = None
            best_history = None
            best_snapshots = None
            best_fitness_value = float("inf")
            num_restarts = 5
            for restart in range(num_restarts):
                # Vary seed to randomize initialization; fall back to time-based if seed is None.
                seed_offset = restart
                seeded_params = replace(params, seed=(params.seed or 0) + seed_offset)
                layout_r, history_r, snapshots_r = firefly_optimize(
                    env=env,
                    weights=weights_sweep,
                    params=seeded_params,
                    num_routers=count,
                )
                fitness_r = history_r[-1]["best_fitness"]
                if fitness_r < best_fitness_value:
                    best_fitness_value = fitness_r
                    best_layout = layout_r
                    best_history = history_r
                    best_snapshots = snapshots_r

            history = best_history
            snapshots = best_snapshots
            best = history[-1]
            print(
                f"  Routers {count:2d}: best fitness {best['best_fitness']:.4f}, "
                f"coverage {best['coverage_percent']:.1f}% (best of {num_restarts} restarts)"
            )
            # Show weighted penalty breakdown for transparency.
            breakdown = evaluate_layout(best_layout, env, weights_sweep, params)
            contrib_cov = weights_sweep.coverage * breakdown["coverage_penalty"]
            contrib_conn = weights_sweep.connectivity * breakdown["connectivity_penalty"]
            contrib_min = weights_sweep.min_distance * breakdown["min_distance_penalty"]
            contrib_obs = weights_sweep.obstruction * breakdown["obstruction_penalty"]
            contrib_cost = weights_sweep.cost * breakdown["cost_penalty"]
            print(
                f"    fitness = "
                f"{weights_sweep.coverage:.2f}*cov({breakdown['coverage_penalty']:.3f}) + "
                f"{weights_sweep.connectivity:.2f}*conn({breakdown['connectivity_penalty']:.3f}) + "
                f"{weights_sweep.min_distance:.2f}*min_d({breakdown['min_distance_penalty']:.3f}) + "
                f"{weights_sweep.obstruction:.2f}*obstr({breakdown['obstruction_penalty']:.3f}) + "
                f"{weights_sweep.cost:.2f}*cost({breakdown['cost_penalty']:.3f}) "
                f"= {contrib_cov + contrib_conn + contrib_min + contrib_obs + contrib_cost:.4f}"
            )
            sweep_counts.append(count)
            sweep_fitness.append(best["best_fitness"])
            sweep_coverage.append(best["coverage_percent"])

            prefix = os.path.join(sweep_dir, f"r{count:02d}_")
            plot_convergence(history, path=f"{prefix}convergence.png")
            plot_layout(env, best_layout, path=f"{prefix}layout.png")
            plot_coverage(history, path=f"{prefix}coverage.png")
            plot_best_layouts_overview(
                env,
                snapshots,
                iterations_to_show=[0, params.iterations // 2, params.iterations],
                path=f"{prefix}layout_overview.png",
            )
            plot_population_pca(
                snapshots,
                params,
                iterations_to_show=[0, params.iterations // 2, params.iterations],
                path=f"{prefix}pca.png",
            )
        plot_sweep_summary(
            sweep_counts,
            sweep_fitness,
            sweep_coverage,
            path=os.path.join(sweep_dir, "sweep_summary.png"),
        )
        total_elapsed = time.time() - sweep_start
        print(f"\nTotal sweep time: {total_elapsed:.1f}s")
        print(f"\nSaved per-count figures under {sweep_dir}/ and summary sweep_summary.png.")
    else:
        raise ValueError("mode must be 'variable' or 'sweep'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Firefly-based LoRa placement optimizer")
    parser.add_argument(
        "--mode",
        choices=["variable", "sweep"],
        default="variable",
        help="variable: optimizer controls router count with cost penalty; "
             "sweep: run fixed counts 10-20 with 100 iterations each.",
    )
    args = parser.parse_args()
    run_demo(mode=args.mode)

from __future__ import annotations

import os
from typing import Dict, List, Sequence
import numpy as np
import matplotlib.pyplot as plt

# Ensure matplotlib can write its config/cache in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from env import CityEnvironment, Point
from params import FireflyParams


def plot_obstruction_map(env: CityEnvironment, path: str = "obstruction_map.png") -> None:
    """Save the obstruction heatmap as a standalone image."""
    plt.figure(figsize=(6, 6))
    plt.imshow(
        env.obstruction,
        origin="lower",
        extent=[0, env.width, 0, env.height],
        cmap="YlOrRd",
        alpha=0.9,
    )
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Obstruction map")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_convergence(history: List[Dict[str, float]], path: str) -> None:
    """Plot best fitness over iterations."""
    iterations = [h["iteration"] for h in history]
    best = [h["best_fitness"] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(iterations, best, marker="o", markersize=3)
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness (lower is better)")
    plt.title("Firefly convergence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_router_cost(history: List[Dict[str, float]], path: str) -> None:
    """Plot router count and cost penalty over iterations on dual axes."""
    iterations = [h["iteration"] for h in history]
    routers = [h["router_count"] for h in history]
    costs = [h["cost_penalty"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6, 4))
    color1 = "tab:blue"
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Router count", color=color1)
    ax1.plot(iterations, routers, color=color1, marker="o", markersize=3)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "tab:red"
    ax2.set_ylabel("Cost penalty", color=color2)
    ax2.plot(iterations, costs, color=color2, linestyle="--", marker="x", markersize=3)
    ax2.tick_params(axis="y", labelcolor=color2)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(history: List[Dict[str, float]], path: str) -> None:
    """Plot coverage percent over iterations."""
    iterations = [h["iteration"] for h in history]
    coverage = [h["coverage_percent"] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(iterations, coverage, marker="o", markersize=3, color="green", label="Coverage")
    plt.xlabel("Iteration")
    plt.ylabel("Coverage (%)")
    plt.title("Coverage over iterations")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_layout(env: CityEnvironment, layout: Sequence[Point], path: str) -> None:
    """Plot final router layout over the obstruction heatmap."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(
        env.obstruction,
        origin="lower",
        extent=[0, env.width, 0, env.height],
        cmap="YlOrRd",
        alpha=0.7,
    )
    xs, ys = zip(*layout)
    ax.scatter(xs, ys, c="blue", edgecolors="white", s=80, label="Routers")
    for (x, y) in layout:
        circle = plt.Circle((x, y), env.lora_radius, color="blue", alpha=0.15)
        ax.add_patch(circle)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Final router placement with obstruction heatmap")
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_snapshots(
    env: CityEnvironment,
    snapshots: List[Dict[str, object]],
    output_dir: str = "snapshots",
) -> None:
    """Save one image per iteration to visualize convergence."""
    os.makedirs(output_dir, exist_ok=True)
    for snap in snapshots:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(
            env.obstruction,
            origin="lower",
            extent=[0, env.width, 0, env.height],
            cmap="YlOrRd",
            alpha=0.6,
        )
        xs, ys = zip(*snap["best_layout"])
        ax.scatter(xs, ys, c="blue", edgecolors="white", s=70)
        ax.set_title(f"Iteration {snap['iteration']}\nFitness {snap['best_fitness']:.3f}")
        ax.set_xlim(0, env.width)
        ax.set_ylim(0, env.height)
        fig.tight_layout()
        out_path = os.path.join(output_dir, f"snapshot_{int(snap['iteration']):03d}.png")
        fig.savefig(out_path, dpi=120)
        plt.close(fig)


def plot_population_snapshots(
    env: CityEnvironment,
    snapshots: List[Dict[str, object]],
    iterations_to_show: List[int],
    path: str = "snapshots_overview.png",
) -> None:
    """Plot full populations at selected iterations to visualize convergence."""
    cols = len(iterations_to_show)
    plt.figure(figsize=(5 * cols, 5))
    for idx, iteration in enumerate(iterations_to_show):
        snap = next((s for s in snapshots if s["iteration"] == iteration), None)
        if snap is None:
            continue
        plt.subplot(1, cols, idx + 1)
        for layout in snap["population"]:
            xs, ys = zip(*layout)
            plt.scatter(xs, ys, c="blue", edgecolors="white", s=25, alpha=0.4)
        plt.title(f"Iteration {iteration}\nPopulation (fireflies)")
        plt.xlim(0, env.width)
        plt.ylim(0, env.height)
        plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_best_layouts_overview(
    env: CityEnvironment,
    snapshots: List[Dict[str, object]],
    iterations_to_show: List[int],
    path: str = "layout_overview.png",
) -> None:
    """Plot best layouts at selected iterations over obstruction heatmap."""
    cols = len(iterations_to_show)
    plt.figure(figsize=(5 * cols, 5))
    for idx, iteration in enumerate(iterations_to_show):
        snap = next((s for s in snapshots if s["iteration"] == iteration), None)
        if snap is None:
            continue
        plt.subplot(1, cols, idx + 1)
        plt.imshow(
            env.obstruction,
            origin="lower",
            extent=[0, env.width, 0, env.height],
            cmap="YlOrRd",
            alpha=0.7,
        )
        xs_best, ys_best = zip(*snap["best_layout"])
        plt.scatter(xs_best, ys_best, c="blue", edgecolors="white", s=70, label="Routers")
        for (x, y) in snap["best_layout"]:
            circle = plt.Circle((x, y), env.lora_radius, color="blue", alpha=0.15)
            plt.gca().add_patch(circle)
        plt.title(f"Iteration {iteration}\nFitness {snap['best_fitness']:.3f}")
        plt.xlim(0, env.width)
        plt.ylim(0, env.height)
        plt.legend()
        plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_population_pca(
    snapshots: List[Dict[str, object]],
    params: FireflyParams,
    iterations_to_show: List[int],
    path: str = "snapshots_pca.png",
) -> None:
    """Project firefly layouts into 2D with PCA to visualize clustering/convergence."""
    cols = len(iterations_to_show)
    plt.figure(figsize=(5 * cols, 5))
    for idx, iteration in enumerate(iterations_to_show):
        snap = next((s for s in snapshots if s["iteration"] == iteration), None)
        if snap is None:
            continue
        population = snap["population"]
        vectors = []
        for layout in population:
            flat = []
            for router in layout[: params.max_routers]:
                flat.extend([router[0], router[1]])
            while len(flat) < 2 * params.max_routers:
                flat.append(0.0)
            vectors.append(flat)
        data = np.array(vectors)
        data_mean = data.mean(axis=0)
        centered = data - data_mean
        u, s, vh = np.linalg.svd(centered, full_matrices=False)
        components = vh[:2]
        projected = centered @ components.T

        plt.subplot(1, cols, idx + 1)
        plt.scatter(projected[:, 0], projected[:, 1], c="blue", alpha=0.5, s=25)
        plt.title(f"Iteration {iteration}\nPopulation PCA")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.grid(True, alpha=0.2)
        plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_sweep_summary(
    router_counts: List[int],
    fitness: List[float],
    coverage: List[float],
    path: str,
) -> None:
    """Plot fitness and coverage vs router count for the sweep."""
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.set_xlabel("Router count")
    ax1.set_ylabel("Fitness (lower=better)")
    ax1.plot(router_counts, fitness, marker="o", color="blue", label="Fitness")
    ax1.tick_params(axis="y")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Coverage (%)")
    ax2.plot(router_counts, coverage, marker="s", color="green", label="Coverage")
    ax2.tick_params(axis="y")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

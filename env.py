from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import random

Point = Tuple[float, float]


@dataclass
class CityEnvironment:
    """Environment description: integer grid, obstruction map, and radio ranges."""

    width: int
    height: int
    obstruction: List[List[float]]
    lora_radius: float = 5.0
    obstruction_effect: float = 0.0

    def __post_init__(self) -> None:
        # Keep dimensions as integers so grid points stay on integer coordinates.
        self.width = int(self.width)
        self.height = int(self.height)

        if not self.obstruction:
            raise ValueError("Obstruction map cannot be empty.")
        self.rows = len(self.obstruction)
        self.cols = len(self.obstruction[0])
        if any(len(row) != self.cols for row in self.obstruction):
            raise ValueError("Obstruction map rows must all be the same length.")
        self.grid_points = self._build_grid()

    def _build_grid(self) -> List[Tuple[Point, float]]:
        """Pre-compute grid cells (integer coordinates) and their obstruction coefficient."""
        grid: List[Tuple[Point, float]] = []
        for x in range(self.width + 1):
            for y in range(self.height + 1):
                point = (x, y)
                grid.append((point, self.obstruction_at(point)))
        return grid

    def obstruction_at(self, point: Point) -> float:
        """Look up the obstruction coefficient (0-1) at a point."""
        x, y = point
        col = min(int((x / self.width) * self.cols), self.cols - 1) if self.width > 0 else 0
        row = min(int((y / self.height) * self.rows), self.rows - 1) if self.height > 0 else 0
        return self.obstruction[row][col]

    def clamp(self, point: Point) -> Point:
        """Keep a point inside the rectangular city boundary."""
        x, y = point
        return (
            max(0.0, min(self.width, x)),
            max(0.0, min(self.height, y)),
        )

    def random_layout(self, num_routers: int) -> List[Point]:
        return [
            (random.uniform(0.0, self.width), random.uniform(0.0, self.height))
            for _ in range(num_routers)
        ]

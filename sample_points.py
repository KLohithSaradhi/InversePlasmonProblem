#!/usr/bin/env python3
"""Generate synthetic 2-D point sets for ``forward.py``.

The output uses the position layout expected by the forward solver: the first
row contains all x coordinates and the second row contains all y coordinates.
For example:

    python sample_points.py moons --n-points 200 --noise 0.025
    python sample_points.py gaussians -n 300 --clusters 4 --seed 7
    python sample_points.py circles -n 150 --output circle_input.json

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


Point = Tuple[float, float]


# These are the same practical defaults used by the forward run examples.
# They make the generated file immediately consumable by forward.py.
DEFAULT_FORWARD_INPUT = {
    "frequency_range": [0.1, 5.0],
    "frequency_resolution": 100,
    "q": 1.0,
    "electron_charge": 1.0,
    "epsilon_b": 2.0,
    "u0": 1.0,
    "gamma": 0.01,
    "fermi_level": 0.0,
    "boltzmann_constant": 8.617333262e-5,
    "temperature": 300.0,
}


def _check_count(n_points: int) -> None:
    if n_points < 1:
        raise ValueError("n_points must be at least 1")


def sample_uniform(n_points: int, rng: random.Random, **_: object) -> List[Point]:
    """Sample points uniformly from the unit square."""

    _check_count(n_points)
    return [(rng.random(), rng.random()) for _ in range(n_points)]


def sample_gaussians(
    n_points: int,
    rng: random.Random,
    *,
    noise: float = 0.04,
    clusters: int = 3,
    **_: object,
) -> List[Point]:
    """Sample an evenly weighted mixture of Gaussian clusters."""

    _check_count(n_points)
    if clusters < 1:
        raise ValueError("clusters must be at least 1")

    radius = 0.27 if clusters > 1 else 0.0
    centers = [
        (
            0.5 + radius * math.cos(2.0 * math.pi * i / clusters),
            0.5 + radius * math.sin(2.0 * math.pi * i / clusters),
        )
        for i in range(clusters)
    ]
    points = []
    for i in range(n_points):
        center_x, center_y = centers[i % clusters]
        points.append(
            (rng.gauss(center_x, noise), rng.gauss(center_y, noise))
        )
    rng.shuffle(points)
    return points


def sample_moons(
    n_points: int,
    rng: random.Random,
    *,
    noise: float = 0.04,
    **_: object,
) -> List[Point]:
    """Sample two interlocking half circles (the classic two-moons set)."""

    _check_count(n_points)
    points = []
    for i in range(n_points):
        angle = rng.uniform(0.0, math.pi)
        if i % 2 == 0:
            # Map the usual first moon from x=[-1, 1], y=[0, 1].
            x = (math.cos(angle) + 1.0) / 3.0
            y = 0.25 + 0.5 * math.sin(angle)
        else:
            # Offset and invert the second moon.
            x = (2.0 - math.cos(angle)) / 3.0
            y = 0.25 + 0.5 * (0.5 - math.sin(angle))
        points.append((x + rng.gauss(0.0, noise), y + rng.gauss(0.0, noise)))
    rng.shuffle(points)
    return points


def sample_circles(
    n_points: int,
    rng: random.Random,
    *,
    noise: float = 0.04,
    factor: float = 0.5,
    **_: object,
) -> List[Point]:
    """Sample two concentric circles; ``factor`` is the inner/outer radius."""

    _check_count(n_points)
    if not 0.0 < factor < 1.0:
        raise ValueError("factor must be between 0 and 1")

    points = []
    for i in range(n_points):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = 0.42 * (1.0 if i % 2 == 0 else factor)
        radius += rng.gauss(0.0, noise)
        points.append(
            (0.5 + radius * math.cos(angle), 0.5 + radius * math.sin(angle))
        )
    rng.shuffle(points)
    return points


def sample_lines(
    n_points: int,
    rng: random.Random,
    *,
    noise: float = 0.01,
    lines: int = 3,
    **_: object,
) -> List[Point]:
    """Sample several parallel diagonal line segments."""

    _check_count(n_points)
    if lines < 1:
        raise ValueError("lines must be at least 1")

    angle = math.radians(25.0)
    along = (math.cos(angle), math.sin(angle))
    normal = (-along[1], along[0])
    offsets = [0.0] if lines == 1 else [
        -0.25 + 0.5 * i / (lines - 1) for i in range(lines)
    ]
    points = []
    for i in range(n_points):
        distance = rng.uniform(-0.36, 0.36)
        offset = offsets[i % lines] + rng.gauss(0.0, noise)
        points.append(
            (
                0.5 + distance * along[0] + offset * normal[0],
                0.5 + distance * along[1] + offset * normal[1],
            )
        )
    rng.shuffle(points)
    return points


def sample_spiral(
    n_points: int,
    rng: random.Random,
    *,
    noise: float = 0.04,
    **_: object,
) -> List[Point]:
    """Sample two intertwined Archimedean spiral arms."""

    _check_count(n_points)
    points = []
    for i in range(n_points):
        arm = i % 2
        progress = rng.random()
        angle = 3.5 * math.pi * progress + arm * math.pi
        radius = 0.05 + 0.39 * progress
        points.append(
            (
                0.5 + radius * math.cos(angle) + rng.gauss(0.0, noise),
                0.5 + radius * math.sin(angle) + rng.gauss(0.0, noise),
            )
        )
    rng.shuffle(points)
    return points


def sample_grid(n_points: int, rng: random.Random, **_: object) -> List[Point]:
    """Create approximately square, evenly spaced grid points."""

    _check_count(n_points)
    columns = math.ceil(math.sqrt(n_points))
    rows = math.ceil(n_points / columns)
    points = [
        (
            0.5 if columns == 1 else 0.1 + 0.8 * column / (columns - 1),
            0.5 if rows == 1 else 0.1 + 0.8 * row / (rows - 1),
        )
        for row in range(rows)
        for column in range(columns)
    ][:n_points]
    rng.shuffle(points)
    return points


SAMPLERS: Dict[str, Callable[..., List[Point]]] = {
    "uniform": sample_uniform,
    "gaussians": sample_gaussians,
    "moons": sample_moons,
    "circles": sample_circles,
    "lines": sample_lines,
    "spiral": sample_spiral,
    "grid": sample_grid,
}


def generate_points(
    shape: str,
    n_points: int,
    *,
    seed: Optional[int] = None,
    noise: float = 0.04,
    clusters: int = 3,
    lines: int = 3,
    factor: float = 0.5,
) -> List[Point]:
    """Generate one named point set in unit-square coordinates."""

    if shape not in SAMPLERS:
        raise ValueError("unknown shape {!r}".format(shape))
    if noise < 0.0:
        raise ValueError("noise must be non-negative")
    rng = random.Random(seed)
    return SAMPLERS[shape](
        n_points,
        rng,
        noise=noise,
        clusters=clusters,
        lines=lines,
        factor=factor,
    )


def positions_by_coordinate(
    points: Sequence[Point], bounds: Sequence[float] = (1.0, 1.0)
) -> List[List[float]]:
    """Scale points to ``bounds`` and transpose them to the solver's K x N layout."""

    if len(bounds) != 2 or any(value <= 0.0 for value in bounds):
        raise ValueError("bounds must contain two positive values")
    # Noise can place an occasional point just outside the nominal unit square.
    # Clamping keeps every generated geometry inside the requested domain.
    x_values = [min(1.0, max(0.0, x)) * bounds[0] for x, _ in points]
    y_values = [min(1.0, max(0.0, y)) * bounds[1] for _, y in points]
    return [x_values, y_values]


def build_input(
    points: Sequence[Point], bounds: Sequence[float] = (1.0, 1.0)
) -> Dict[str, object]:
    """Build a complete JSON payload accepted by ``forward.py``."""

    payload: Dict[str, object] = {
        "positions": positions_by_coordinate(points, bounds)
    }
    payload.update(DEFAULT_FORWARD_INPUT)
    return payload


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic 2-D positions and write a forward.py input file."
    )
    parser.add_argument(
        "shape",
        nargs="?",
        default="gaussians",
        choices=sorted(SAMPLERS),
        help="point-set shape (default: gaussians)",
    )
    parser.add_argument("--n-points", "-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise",
        type=float,
        default=0.04,
        help="Gaussian coordinate/radial noise (default: 0.04)",
    )
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--lines", type=int, default=3)
    parser.add_argument(
        "--factor", type=float, default=0.5, help="inner circle radius factor"
    )
    parser.add_argument(
        "--bounds",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        default=(1.0, 1.0),
    )
    parser.add_argument("--output", "-o", type=Path, default=Path("runs/forward_generated.json"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _argument_parser().parse_args(argv)
    points = generate_points(
        args.shape,
        args.n_points,
        seed=args.seed,
        noise=args.noise,
        clusters=args.clusters,
        lines=args.lines,
        factor=args.factor,
    )
    payload = build_input(points, args.bounds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        "Wrote {} {} points to {}".format(
            args.n_points, args.shape, args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

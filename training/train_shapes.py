"""
Section 09: how do depth and neuron count change the result? Trains differently shaped
networks on real data whose classes overlap (Wisconsin breast tumors, two measurements)
and scores them on tumors they never saw.

Every network is a chain of 2 -> N ReLU -> 2 blocks; only the widths N differ:
  * depth  - 1, 2, 3 and 6 blocks of 128 neurons
  * width  - 3 blocks, all with the same N, from 1 to 10000
  * shapes - 3 blocks of growing or shrinking width, in mirrored pairs (equal neuron totals)

Scores cover several seeds (the starting weights); the plots come from the first seed.
Exports predictions, not weights: public/data/shapes.json.

Usage:  python training/train_shapes.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from contourpy import contour_generator
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from train import HIDDEN, SEED, Net, identity_init, round_list

SEEDS = tuple(range(SEED, SEED + 10))
SPLIT_SEED = 3
N_TRAIN = 120
FEATURES = ("mean radius", "mean texture")
CLASS_NAMES = ("benign", "malignant")  # label 0, label 1
LEARNING_RATE = 4e-4
STEPS = 2500
REACH_ACC = 0.99
FIELD_RES = 72      # shading only: the boundary below is traced much finer
BOUNDARY_RES = 640  # some nets fold a crease under 1/100 of the plot wide; 72 cells break it into dashes
BOUNDARY_TOL = 2e-3  # simplification tolerance, as a fraction of the plot width
EVAL_CHUNK = 16384  # rows per forward pass, so the 2048-wide nets don't need gigabytes
EXTENT_PAD = 0.06
GRID_LINES = 13     # each way
GRID_SAMPLES = 49   # points along each line, enough to show the folds

DEPTHS = (1, 2, 3, 6)
WIDTHS = (1, 4, 16, 64, 128, 256, 512, 2048, 10000)
SHAPES = (
    (128, 256, 2048), (2048, 256, 128),
    (128, 256, 512), (512, 256, 128),
    (4, 16, 64), (64, 16, 4),
)
OUT_PATH = Path(__file__).resolve().parent.parent / "public" / "data" / "shapes.json"


def make_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training and unseen tumors, both standardized with the training statistics."""
    bc = load_breast_cancer()
    names = list(bc.feature_names)
    x = bc.data[:, [names.index(f) for f in FEATURES]]
    y = 1 - bc.target  # sklearn uses 0 = malignant; flip so 1 = malignant
    x, xt, y, yt = train_test_split(x, y, train_size=N_TRAIN, stratify=y, random_state=SPLIT_SEED)
    mean, std = x.mean(axis=0), x.std(axis=0)
    return (
        ((x - mean) / std).astype(np.float32), y.astype(np.float32),
        ((xt - mean) / std).astype(np.float32), yt.astype(np.float32),
    )


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(((logits > 0).float() == y).float().mean())


def make_extent(x: np.ndarray) -> dict:
    lo, hi = x.min(axis=0), x.max(axis=0)
    center = (lo + hi) / 2
    half = float((hi - lo).max() / 2 * (1 + EXTENT_PAD))
    return {"cx": round(float(center[0]), 4), "cy": round(float(center[1]), 4), "half": round(half, 4)}


def lattice(ext: dict, res: int = FIELD_RES) -> np.ndarray:
    """Cell centers of the plot, row 0 at the top."""
    t = (np.arange(res) + 0.5) / res * 2 * ext["half"]
    xs, ys = ext["cx"] - ext["half"] + t, ext["cy"] + ext["half"] - t
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32)


def train_once(widths: tuple[int, ...], seed: int, x: torch.Tensor, y: torch.Tensor) -> tuple[Net, int | None]:
    """Full-batch Adam. Also returns the first step with training accuracy >= REACH_ACC."""
    torch.manual_seed(seed)
    net = Net(True, widths)
    identity_init(net, np.random.default_rng(seed))
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    bce = nn.BCEWithLogitsLoss()
    reached: int | None = None
    for step in range(STEPS):
        logits, _ = net(x)
        if reached is None and accuracy(logits, y) >= REACH_ACC:
            reached = step
        loss = bce(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net, reached


def grid_points(ext: dict) -> np.ndarray:
    """Evenly spaced lines over the plot: first the vertical ones, then the horizontal ones."""
    at = np.linspace(-1, 1, GRID_LINES) * ext["half"]
    along = np.linspace(-1, 1, GRID_SAMPLES) * ext["half"]
    vertical = [(ext["cx"] + a, ext["cy"] + b) for a in at for b in along]
    horizontal = [(ext["cx"] + b, ext["cy"] + a) for a in at for b in along]
    return np.array(vertical + horizontal, dtype=np.float32)


def short_list(arr: np.ndarray) -> list:
    """4 significant digits: deep layers reach the hundreds, so fixed decimals waste space."""
    return [float(f"{v:.4g}") for v in arr.ravel()]


def plane_layers(net: Net, x: torch.Tensor, ext: dict) -> dict:
    """Where the training tumors and the grid sit in the input and after every block, plus the final line."""
    _, points = net(x)
    _, grids = net(torch.tensor(grid_points(ext)))
    return {
        "layers": [{"points": short_list(p.numpy()), "grid": short_list(g.numpy())} for p, g in zip(points, grids)],
        "head": round_list(np.append(net.head.weight.numpy()[0], net.head.bias.numpy())),
    }


def field_percent(net: Net, ext: dict) -> list[int]:
    """p(malignant) in percent over the plot."""
    field = torch.sigmoid(net(torch.tensor(lattice(ext)))[0]).numpy()
    return np.round(field * 100).astype(int).tolist()


def simplify(line: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: drop vertices that sit within tol of the chord between their neighbours."""
    keep = np.zeros(len(line), dtype=bool)
    keep[[0, -1]] = True
    stack = [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = line[i], line[j]
        ab = b - a
        rel = line[i + 1:j] - a
        cross = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0])
        norm = np.hypot(*ab)
        dist = cross / norm if norm > 0 else np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return line[keep]


def boundary_lines(net: Net, ext: dict) -> list[list]:
    """The p = 0.5 boundary traced on a fine lattice, as flat [x, y, ...] polylines in plot coordinates."""
    pts = torch.tensor(lattice(ext, BOUNDARY_RES))
    logits = torch.cat([net(chunk)[0] for chunk in pts.split(EVAL_CHUNK)]).numpy()
    z = logits.reshape(BOUNDARY_RES, BOUNDARY_RES)
    cell = 2 * ext["half"] / BOUNDARY_RES
    x0, y0 = ext["cx"] - ext["half"] + cell / 2, ext["cy"] + ext["half"] - cell / 2
    lines = []
    for seg in contour_generator(z=z).lines(0.0):  # logit 0 is p = 0.5
        xy = np.column_stack([x0 + seg[:, 0] * cell, y0 - seg[:, 1] * cell])
        lines.append(round_list(simplify(xy, BOUNDARY_TOL * 2 * ext["half"]).ravel()))
    return lines


def learned_run(widths: tuple[int, ...], test_accs: list[float], data: tuple[torch.Tensor, ...], ext: dict) -> dict:
    """The best run, for when the plotted one is dead (same answer everywhere, so no boundary)."""
    x, y, xt, yt = data
    run = int(np.argmax(test_accs))
    net, _ = train_once(widths, SEEDS[run], x, y)
    with torch.no_grad():
        return {
            "run": run + 1,
            "trainAcc": round(accuracy(net(x)[0], y), 4),
            "testAcc": round(accuracy(net(xt)[0], yt), 4),
            "field": field_percent(net, ext),
            "boundary": boundary_lines(net, ext),
            **plane_layers(net, x, ext),
        }


def evaluate(widths: tuple[int, ...], data: tuple[np.ndarray, ...], ext: dict) -> dict:
    x, y, xt, yt = (torch.tensor(a) for a in data)
    train_accs, test_accs, reached = [], [], []
    result: dict = {}
    for seed in SEEDS:
        net, step = train_once(widths, seed, x, y)
        with torch.no_grad():
            logits, _ = net(x)
            train_accs.append(accuracy(logits, y))
            test_accs.append(accuracy(net(xt)[0], yt))
            reached.append(step)
            if seed == SEEDS[0]:
                result = {
                    "field": field_percent(net, ext),
                    "boundary": boundary_lines(net, ext),
                    **plane_layers(net, x, ext),
                }
    if min(result["field"]) == max(result["field"]):
        result = {**result, "learned": learned_run(widths, test_accs, (x, y, xt, yt), ext)}
    hit = [s for s in reached if s is not None]
    summary = {
        "widths": list(widths),
        "params": sum(p.numel() for p in net.parameters()),
        "trainAcc": round(float(np.mean(train_accs)), 4),
        "testAcc": round(float(np.mean(test_accs)), 4),
        "testAccs": [round(a, 4) for a in test_accs],
        "reachedRuns": len(hit),
        "reachedStep": int(np.median(hit)) if hit else None,
        "shownTrainAcc": round(train_accs[0], 4),
        "shownTestAcc": round(test_accs[0], 4),
    }
    print(summary, flush=True)
    return {**summary, **result}


def line_baseline(data: tuple[np.ndarray, ...], ext: dict) -> dict:
    x, y, xt, yt = data
    clf = LogisticRegression(C=1e4).fit(x, y)
    return {
        "trainAcc": round(float(clf.score(x, y)), 4),
        "testAcc": round(float(clf.score(xt, yt)), 4),
        "field": np.round(clf.predict_proba(lattice(ext))[:, 1] * 100).astype(int).tolist(),
    }


def main() -> None:
    data = make_data()
    ext = make_extent(data[0])
    configs = {
        "depth": [(HIDDEN,) * d for d in DEPTHS],
        "width": [(w,) * 3 for w in WIDTHS],
        "shapes": list(SHAPES),
    }
    results = {w: evaluate(w, data, ext) for w in dict.fromkeys(sum(configs.values(), []))}
    payload = {
        "meta": {
            "steps": STEPS, "learningRate": LEARNING_RATE, "seeds": len(SEEDS), "reachAcc": REACH_ACC,
            "nTrain": len(data[1]), "nTest": len(data[3]), "features": list(FEATURES), "classNames": list(CLASS_NAMES), "fieldRes": FIELD_RES,
            "gridSamples": GRID_SAMPLES, "extent": ext,
        },
        "data": {"x": round_list(data[0]), "y": data[1].astype(int).tolist()},
        "line": line_baseline(data, ext),
        **{group: [results[w] for w in widths] for group, widths in configs.items()},
    }
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

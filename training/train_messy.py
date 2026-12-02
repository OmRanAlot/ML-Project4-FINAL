"""
Train the "messy data" epilogue: the same kind of network on a real dataset whose
classes overlap, exported so the browser can replay it overfitting.

Data: Wisconsin Diagnostic Breast Cancer (scikit-learn's `load_breast_cancer`), two features:
mean radius (tumor size) and mean texture. A straight line gets ~89% here, about the same as
on the moons, but this time the classes genuinely overlap, so no network can do much better.

Exports to public/data/messy.json:
  * run   - one 3-block network trained far past its best point, with frames dense early and
            sparse late (train/validation accuracy + weights per frame). No smoothness penalty:
            this run is meant to show what an unconstrained network does.
  * depth - final weights after the same training budget for 1, 2, 3 and 6 blocks.

Usage:  python training/train_messy.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from train import HIDDEN, Net, export_params, identity_init, round_list

SEED = 7
SPLIT_SEED = 3
N_TRAIN = 120
FEATURES = ("mean radius", "mean texture")
CLASS_NAMES = ("benign", "malignant")  # label 0, label 1
LEARNING_RATE = 4e-4
STEPS = 2500
RUN_BLOCKS = 3
RUN_FRAMES = 72
DEPTHS = (1, 2, 3, 6)
EVAL_EVERY = 25
OUT_PATH = Path(__file__).resolve().parent.parent / "public" / "data" / "messy.json"


@dataclass(frozen=True)
class Split:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def make_split() -> Split:
    bc = load_breast_cancer()
    names = list(bc.feature_names)
    x = bc.data[:, [names.index(f) for f in FEATURES]]
    y = 1 - bc.target  # sklearn uses 0 = malignant; flip so 1 = malignant
    x_tr, x_va, y_tr, y_va = train_test_split(x, y, train_size=N_TRAIN, stratify=y, random_state=SPLIT_SEED)
    # Standardize with training statistics only: the validation set must stay unseen.
    mean, std = x_tr.mean(axis=0), x_tr.std(axis=0)
    return Split(
        x_train=((x_tr - mean) / std).astype(np.float32),
        y_train=y_tr.astype(np.float32),
        x_val=((x_va - mean) / std).astype(np.float32),
        y_val=y_va.astype(np.float32),
        mean=mean,
        std=std,
    )


def frame_steps(total: int, count: int) -> set[int]:
    """Quadratically spaced steps: dense while the network is still learning, sparse later."""
    t = np.linspace(0.0, 1.0, count)
    return set(np.unique(np.round(t**2 * total).astype(int)).tolist())


def accuracy(net: Net, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        logits, _ = net(x)
    return float(((logits > 0).float() == y).float().mean())


def fresh_net(n_blocks: int) -> Net:
    torch.manual_seed(SEED)
    net = Net(True, n_blocks)
    identity_init(net, np.random.default_rng(SEED))
    return net


def train(n_blocks: int, split: Split, snapshot_at: set[int]) -> dict:
    """Plain full-batch Adam on the training set only. Returns frames plus the validation peak."""
    xt, yt = torch.tensor(split.x_train), torch.tensor(split.y_train)
    xv, yv = torch.tensor(split.x_val), torch.tensor(split.y_val)
    net = fresh_net(n_blocks)
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    bce = nn.BCEWithLogitsLoss() # binary cross entropy
    frames: list[dict] = []
    best_val, best_step = -1.0, 0

    for step in range(STEPS + 1):
        if step % EVAL_EVERY == 0:
            val = accuracy(net, xv, yv)
            if val > best_val:
                best_val, best_step = val, step
        if step in snapshot_at:
            frames.append({
                "step": step,
                "trainAcc": round(accuracy(net, xt, yt), 4),
                "valAcc": round(accuracy(net, xv, yv), 4),
                "params": export_params(net),
            })
        if step == STEPS:
            break
        logits, _ = net(xt)
        loss = bce(logits, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    return {"blocks": n_blocks, "frames": frames, "bestVal": round(best_val, 4), "bestStep": best_step}


def line_baseline(split: Split) -> dict:
    """The best straight line in the input space, fit on training data only."""
    clf = LogisticRegression()
    clf.fit(split.x_train, split.y_train)
    return {
        "trainAcc": round(float(clf.score(split.x_train, split.y_train)), 4),
        "valAcc": round(float(clf.score(split.x_val, split.y_val)), 4),
    }


def main() -> None:
    split = make_split()
    run = train(RUN_BLOCKS, split, frame_steps(STEPS, RUN_FRAMES))
    final = run["frames"][-1]
    print(f"run: frames={len(run['frames'])} best val={run['bestVal']}@{run['bestStep']} "
          f"final train={final['trainAcc']} val={final['valAcc']}")

    depth = []
    for n_blocks in DEPTHS:
        result = train(n_blocks, split, {STEPS})
        last = result["frames"][-1]
        print(f"blocks={n_blocks}: train={last['trainAcc']} val={last['valAcc']} "
              f"best val={result['bestVal']}@{result['bestStep']}")
        depth.append({
            "blocks": n_blocks,
            "trainAcc": last["trainAcc"],
            "valAcc": last["valAcc"],
            "bestVal": result["bestVal"],
            "bestStep": result["bestStep"],
            "params": last["params"],
        })

    payload = {
        "meta": {
            "dataset": "Wisconsin Diagnostic Breast Cancer",
            "source": "scikit-learn load_breast_cancer (UCI)",
            "features": list(FEATURES),
            "classNames": list(CLASS_NAMES),
            "featureMean": round_list(split.mean, 4),
            "featureStd": round_list(split.std, 4),
            "nTrain": int(len(split.y_train)),
            "nVal": int(len(split.y_val)),
            "seed": SEED,
            "learningRate": LEARNING_RATE,
            "steps": STEPS,
            "hidden": HIDDEN,
            "line": line_baseline(split),
        },
        "data": {
            "train": {"x": round_list(split.x_train), "y": split.y_train.astype(int).tolist()},
            "val": {"x": round_list(split.x_val), "y": split.y_val.astype(int).tolist()},
        },
        "run": run,
        "depth": depth,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()

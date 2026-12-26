"""M1 fixed-budget continual learning study. Requires Python 3.9+ and NumPy."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import socket
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so all scientific invariants are enforced.")

MODE = "full"
ARTICLE = "ICLR_methodology"
PANELS = ("ogbn-arxiv", "syn-rotating-teacher", "syn-anisotropic-teacher")
METHODS = ("cayley-momentum", "cayley-rsgd", "exp-momentum", "block-adam")
EYE = np.eye(3)
ARCHIVE = Path("ogbn-arxiv/Origin/v1/arxiv.zip")
CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def array_id(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def transpose(x: np.ndarray) -> np.ndarray:
    return x.swapaxes(-2, -1)


def rotation(a: np.ndarray, exponential: bool) -> np.ndarray:
    """Cayley or Rodrigues map of a batch of skew matrices in so(3)."""
    assert a.ndim == 3 and a.shape[1:] == (3, 3)
    if exponential:
        theta = np.sqrt(np.square(a).sum(axis=(1, 2)) / 2)[:, None, None]
        return EYE + np.sinc(theta / np.pi) * a + 0.5 * np.sinc(theta / (2 * np.pi)) ** 2 * (a @ a)
    return np.linalg.solve(EYE - a / 2, EYE + a / 2)


def hat(axes: np.ndarray) -> np.ndarray:
    x, y, z = axes.T
    out = np.zeros((len(x), 3, 3))
    out[:, 0, 1], out[:, 0, 2], out[:, 1, 2] = -z, y, -x
    return out - transpose(out)


def synthetic(path: Path, panel: str) -> Path:
    dest = path / "Synthesis" / panel / ARTICLE / "teacher-v1" / "Ver01"
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "observations.npz"
    meta = dest / "lineage.json"
    if file.exists() and meta.exists():
        if digest(file) != json.loads(meta.read_text(encoding="utf-8"))["sha256"]:
            raise ValueError(f"Changed synthesis file {file}")
        return file
    # Exclusive ownership prevents concurrent generation and accidental overwrites.
    with (dest / "generation.lock").open("x") as lock:
        lock.write(str(os.getpid()))
    try:
        if file.exists() or meta.exists():
            raise ValueError(f"Incomplete prior generation at {dest}")
        rng = np.random.default_rng(7001)
        axes = rng.normal(size=(43, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        head = rng.normal(size=(129, 40))
        times = np.repeat(np.arange(2012, 2018), 1024)
        x = rng.standard_normal((len(times), 128)).astype(np.float32)
        y = np.empty(len(times), dtype=np.int64)
        for t, year in enumerate(range(2012, 2018)):
            mask = times == year
            if panel == "syn-anisotropic-teacher" and t:
                x[mask] *= np.resize([1.0, 0.2, 0.05], 128)
            z = np.pad(x[mask], ((0, 0), (0, 1))).reshape(-1, 43, 3)
            hidden = np.einsum("nbj,bjk->nbk", z, rotation(t * 0.35 * hat(axes), True))
            y[mask] = (hidden.clip(min=0).reshape(-1, 129) @ head).argmax(axis=1)
        np.savez_compressed(file, x=x, y=y, year=times)
        dump(meta, {"sha256": digest(file), "generation": "teacher-v1", "seed": 7001,
                    "numpy": np.__version__, "panel": panel, "years": [2012, 2017],
                    "rows_per_year": 1024, "axis_angle_per_year": 0.35,
                    "split_rule": "study year then independent fixed 80/20 within year"})
        return file
    finally:
        (dest / "generation.lock").unlink()


@dataclass
class Stream:
    x: np.ndarray
    y: np.ndarray
    fit: list[np.ndarray]
    held: list[np.ndarray]
    future: dict[str, np.ndarray]
    identity: dict


def table(archive: zipfile.ZipFile, member: str, dtype: type) -> np.ndarray:
    with archive.open("arxiv/" + member + ".csv.gz") as raw, gzip.GzipFile(fileobj=raw) as stream:
        return np.loadtxt(stream, delimiter=",", dtype=dtype)


def select_labels(archive: zipfile.ZipFile, allowed: np.ndarray, n: int) -> np.ndarray:
    """Unselected lines from the packaged single label file are never parsed as labels."""
    keep = np.zeros(n, dtype=bool)
    keep[allowed] = True
    result = np.full(n, -1, dtype=np.int64)
    with archive.open("arxiv/raw/node-label.csv.gz") as raw, gzip.GzipFile(fileobj=raw) as stream:
        count = 0
        for i, row in enumerate(stream):
            if keep[i]:
                result[i] = int(row)
            count += 1
    assert count == n and np.all((result[allowed] >= 0) & (result[allowed] < 40))
    return result


def prepare(root: Path, panel: str, small: bool) -> Stream:
    future: dict[str, np.ndarray] = {}
    if panel == PANELS[0]:
        path = root / ARCHIVE
        sha = digest(path)
        if sha != CONFIG["archives"][panel]:
            raise ValueError("ogbn-arxiv v1 archive hash mismatch")
        with zipfile.ZipFile(path) as z:
            x = table(z, "raw/node-feat", np.float32)
            year = table(z, "raw/node_year", int)
            official = {key: table(z, f"split/time/{key}", int) for key in ("train", "valid", "test")}
        assert x.shape == (169343, 128) and year.shape == (len(x),)
        assert np.array_equal(np.sort(np.concatenate(list(official.values()))), np.arange(len(x)))
        assert year[official["train"]].max() <= 2017 and np.all(year[official["valid"]] == 2018)
        assert year[official["test"]].min() >= 2019
        train = official["train"]
        future = {key: official[key] for key in ("valid", "test")}
    else:
        path = synthetic(root, panel)
        sha = digest(path)
        if sha != CONFIG["archives"][panel]:
            raise ValueError(f"Use the frozen, transferred teacher panel at {path}")
        with np.load(path, allow_pickle=False) as z:
            x, y, year = z["x"], z["y"], z["year"]
        assert x.shape == (6144, 128) and y.shape == (6144,)
        train = np.arange(len(x))
    fit, held = [], []
    for i, t in enumerate(range(2012, 2018)):
        ids = np.sort(train[year[train] == t])
        perm = np.random.default_rng(8010 + t).permutation(ids)
        if small:
            perm = perm[:5 if i == 0 else 3]
        cut = int(0.8 * len(perm))
        assert 0 < cut < len(perm)
        fit.append(perm[:cut])
        held.append(perm[cut:])
    selected = np.concatenate(fit + held)
    assert np.unique(selected).size == len(selected) and (not small or len(selected) == 20)
    if panel == PANELS[0]:
        with zipfile.ZipFile(path) as z:
            y = select_labels(z, selected, len(x))
        assert not np.any(y[future["test"]] >= 0) and not np.any(y[future["valid"]] >= 0)
    mean, sd = x[fit[0]].mean(axis=0, dtype=np.float64), x[fit[0]].std(axis=0, dtype=np.float64)
    sd = np.where(sd > 1e-8, sd, 1.0)
    x = ((x - mean.astype(np.float32)) / sd.astype(np.float32)).astype(np.float32)
    x = np.pad(x, ((0, 0), (0, 1))).reshape(-1, 43, 3)
    assert np.isfinite(x).all() and y.shape == (len(x),)
    identity = {"origin_sha256": sha, "year_fit_ids": [array_id(i.astype("<i8")) for i in fit],
                "year_hold_ids": [array_id(i.astype("<i8")) for i in held],
                "year_fit_n": [len(i) for i in fit], "year_hold_n": [len(i) for i in held],
                "mean_sha256": array_id(mean.astype("<f8")), "sd_sha256": array_id(sd.astype("<f8")),
                "future_ids": {k: array_id(v.astype("<i8")) for k, v in future.items()}}
    return Stream(x, y, fit, held, future, identity)


@dataclass
class Adam:
    m: np.ndarray
    v: np.ndarray

    def step(self, grad: np.ndarray, t: int, lr: float) -> np.ndarray:
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        return lr * (self.m / (1 - 0.9**t)) / (np.sqrt(self.v / (1 - 0.999**t)) + 1e-8)


class Learner:
    def __init__(self, seed: int, method: str, rate: float):
        rng = np.random.default_rng(seed)
        self.w = np.tile(EYE, (43, 1, 1))
        self.head = rng.normal(0, 1 / np.sqrt(129), (130, 40))
        self.head[-1] = 0.0
        self.method, self.rate, self.t = method, rate, 0
        self.momentum = np.zeros_like(self.w)
        self.block_adam = Adam(np.zeros_like(self.w), np.zeros_like(self.w))
        self.head_adam = Adam(np.zeros_like(self.head), np.zeros_like(self.head))

    def hidden(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, np.einsum("nbj,bjk->nbk", x, self.w)).reshape(-1, 129)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        assert x.shape == (len(y), 43, 3) and np.all((0 <= y) & (y < 40))
        self.t += 1
        h = self.hidden(x)
        logits = h @ self.head[:-1] + self.head[-1]
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(len(y)), y] -= 1.0
        p /= len(y)
        dh = ((p @ self.head[:-1].T) * (h > 0)).reshape(-1, 43, 3)
        grad = np.einsum("nbj,nbk->bjk", x, dh)
        self.head -= self.head_adam.step(np.vstack([h.T @ p, p.sum(axis=0)]), self.t, 0.003)
        if self.method == "block-adam":
            self.w -= self.block_adam.step(grad, self.t, self.rate)
        else:
            body = transpose(self.w) @ grad
            grad = (body - transpose(body)) / 2
            beta = 0 if self.method == "cayley-rsgd" else 0.9
            self.momentum = beta * self.momentum + (1 - beta) * grad
            self.w = self.w @ rotation(-self.rate * self.momentum, self.method == "exp-momentum")
        if not np.isfinite(self.w).all() or not np.isfinite(self.head).all():
            raise FloatingPointError("Non-finite model")

    def correct(self, stream: Stream, ids: np.ndarray, labels: np.ndarray) -> int:
        assert (labels[ids] >= 0).all()
        count = 0
        for start in range(0, len(ids), 2048):
            batch = ids[start:start + 2048]
            prediction = (self.hidden(stream.x[batch]) @ self.head[:-1] + self.head[-1]).argmax(axis=1)
            count += np.count_nonzero(prediction == labels[batch])
        return int(count)

    def diagnostics(self, stream: Stream, ids: np.ndarray) -> tuple[float, float]:
        h = self.hidden(stream.x[ids[:512]])
        h -= h.mean(axis=0)
        values = np.linalg.eigvalsh(h.T @ h).clip(min=0)
        total = values.sum()
        p = values[values > 0] / total if total else np.zeros(0)
        effective_rank = np.exp(-np.dot(p, np.log(p))) if len(p) else 0.0
        residual = np.linalg.norm(transpose(self.w) @ self.w - EYE, axis=(1, 2)).max()
        return float(effective_rank), float(residual)


def batches(ids: np.ndarray, seed: int, year: int, steps: int, batch: int) -> np.ndarray:
    return np.random.default_rng(np.random.SeedSequence([seed, year])).choice(ids, (steps, batch))


def calibrate(s: Stream, method: str, small: bool) -> float:
    rates = [0.001, 0.01, 0.1] if method == "block-adam" else [0.1, 1.0, 10.0]
    schedule = batches(s.fit[0], 2903, 2012, 2 if small else 64, 4 if small else 128)
    scores = []
    for rate in rates:
        model = Learner(2903, method, rate)
        for batch in schedule:
            model.update(s.x[batch], s.y[batch])
        scores.append(model.correct(s, s.held[0], s.y))
    return rates[int(np.argmax(scores))]


def fit_sequence(s: Stream, method: str, rate: float, seed: int, small: bool) -> tuple[Learner, list[dict]]:
    model = Learner(seed, method, rate)
    history = []
    steps, batch_size, probes = (4, 4, (0, 1, 2, 4)) if small else (64, 128, (0, 8, 32, 64))
    for episode in range(1, 6):
        schedule = batches(s.fit[episode], seed, 2012 + episode, steps, batch_size)
        for step in range(steps + 1):
            if step in probes:
                targets = range(1, episode + 1) if step == steps else (episode,)
                for target in targets:
                    ids = s.held[target]
                    correct = model.correct(s, ids, s.y)
                    rank, residual = model.diagnostics(s, ids) if step == steps and target == episode else (None, None)
                    history.append({"year": 2012 + episode, "target": str(2012 + target), "step": step,
                                    "correct": correct, "n": len(ids), "rank": rank, "max_frob": residual})
            if step < steps:
                ids = schedule[step]
                model.update(s.x[ids], s.y[ids])
    return model, history


def numerical_checks() -> None:
    rng = np.random.default_rng(213)
    a = hat(rng.normal(size=(8, 3)))
    for use_exp in (False, True):
        q = rotation(a, use_exp)
        assert np.max(np.abs(transpose(q) @ q - EYE)) < 1e-12 and np.min(np.linalg.det(q)) > 1 - 1e-12
    error = [np.linalg.norm(rotation(a * t, False) - rotation(a * t, True)) for t in (0.01, 0.005)]
    assert 7.9 < error[0] / error[1] < 8.1


def summarize(rows: list[dict], seeds: list[int], early: tuple[int, int]) -> dict:
    differences = []
    for seed in seeds:
        scores = {}
        for method in METHODS[:2]:
            values = [r["correct"] / r["n"] for r in rows if r["panel"] == PANELS[0] and
                      r["method"] == method and r["seed"] == seed and r["step"] in early]
            assert len(values) == 10
            scores[method] = np.mean(values)
        differences.append(float(scores[METHODS[0]] - scores[METHODS[1]]))
    draws = np.random.default_rng(2109).choice(differences, (10000, len(seeds)), replace=True).mean(axis=1)
    return {"metric": "equal-year equal-step mean accuracy fraction; Cayley momentum minus RSGD",
            "paired_differences": differences, "seeds": seeds, "mean": float(np.mean(differences)),
            "bootstrap_percentile_95": np.quantile(draws, [.025, .975]).tolist()}



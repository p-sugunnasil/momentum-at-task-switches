"""CPU reproduction of the Neurocomputing follow-up."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.ndimage import rotate

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "Reviewer_assets"
if not ASSETS.is_dir():
    ASSETS = HERE.parent
sys.path.insert(0, str(ASSETS))
from replay_training import clock, experiment, forks, panels, preparation, real, streams
from optimizer import Adam, Learner, cayley, transpose, verify_math

STEPS = (*range(33), 64, 128)
MARGINS = (0, .1, .25, .5)
DIRECTIONS = ("carry", "reset", "restart") + tuple(
    f"{mode}:{margin}" for margin in MARGINS for mode in ("project", "direction", "length")
)
HEADS = ("frozen-carry", "frozen-reset", "head-reset", "joint-reset")


class Geometric(Learner):
    """Original kernel with independent local head age and diagnostic outputs."""

    def step(self, x, y, policy):
        raw, head_gradient = self.gradients(x, y)
        self.tick += 1
        self.age += 1
        if not policy.startswith("frozen"):
            self.head_age += 1
            self.head -= .01 * self.head_opt.direction(head_gradient, self.head_age)
        body = transpose(self.w) @ raw
        gradient = .5 * (body - transpose(body))
        self.m = .9 * self.m + (1 - .9) * gradient
        memory = self.m / (1 - .9 ** self.age)
        gradient_sq = float(np.vdot(gradient, gradient))
        dot = float(np.vdot(gradient, memory))
        norm = float(np.linalg.norm(memory))
        denom = np.sqrt(gradient_sq) * norm
        cosine = np.clip(dot / denom, -1, 1) if denom else np.nan
        direction = memory
        projection_ratio = np.nan
        active = False
        if policy == "restart" and dot < 0:
            self.age = 1
            self.m = (1 - .9) * gradient
            direction = self.m / (1 - .9)
            active = True
        if ":" in policy:
            mode, margin_text = policy.split(":")
            margin = float(margin_text)
            correction = max(0., margin - dot / gradient_sq) if gradient_sq else 0.
            projected = memory + correction * gradient
            assert np.vdot(gradient, projected) >= margin * gradient_sq - 1e-10 * (1 + gradient_sq)
            projected_norm = float(np.linalg.norm(projected))
            projection_ratio = projected_norm / norm if norm else np.nan
            active = correction > 0
            direction = projected
            if mode == "direction":
                direction = projected * (norm / projected_norm) if projected_norm else memory
            if mode == "length":
                direction = memory * projection_ratio if norm else np.zeros_like(memory)
        self.w = self.w @ cayley(-self.rate * direction)
        assert np.isfinite(self.w).all() and np.isfinite(self.head).all()
        return cosine, projection_ratio, active, self.rate * float(np.linalg.norm(direction))


def geometric(p, seed, rate):
    model = Geometric(p.x.shape[1]*3, p.classes, seed, "carry-bc", rate)
    model.head_age = 0
    return model


def fork(model, policy, rate):
    branch = deepcopy(model)
    branch.rate = rate
    if policy in ("reset", "frozen-reset", "joint-reset"):
        branch.m.fill(0)
        branch.age = 0
    if policy in ("head-reset", "joint-reset"):
        branch.head_opt = Adam(branch.head.shape)
        branch.head_age = 0
    np.testing.assert_array_equal(branch.w, model.w)
    np.testing.assert_array_equal(branch.head, model.head)
    return branch


def calibration_halves(p, root, balance_digits=False):
    fit = p.cal_fit
    if p.name == "uci-beijing-air":
        path = root / "Data" / p.name / "Processed/ICLR_methodology/panel-v1/panel.npz"
        with np.load(path, allow_pickle=False) as data:
            time = data["time"]
        timestamps = time[fit]
        hours = np.unique(timestamps)
        earlier = timestamps < hours[len(hours)//2]
        return fit[earlier], fit[~earlier]
    if balance_digits:
        assert p.name == panels.MNIST
        by_digit = [np.array_split(fit[p.y[fit] == digit], 2) for digit in range(p.classes)]
        return tuple(np.concatenate(half) for half in zip(*by_digit))
    return np.array_split(fit, 2)


def choose_rates(policies, score, low, high):
    costs = {}
    for expansion in range(3):
        for exponent in range(low, high+1):
            rate = 10 ** (exponent / 2)
            if rate not in costs:
                costs[rate] = score(rate)
        grid = sorted(costs)
        values = np.array([costs[rate] for rate in grid])
        assert np.all(np.isfinite(values))
        indices = np.argmin(values, axis=0)
        common_index = int(np.argmin(values.mean(axis=1)))
        if expansion == 2:
            break
        expand_low = common_index == 0 or 0 in indices
        expand_high = common_index == len(grid)-1 or len(grid)-1 in indices
        if not (expand_low or expand_high):
            break
        low -= 2 * expand_low
        high += 2 * expand_high
    records = [{"policy": policy, "rate": rate, "loss": costs[rate][i]}
               for rate in grid for i, policy in enumerate(policies)]
    return grid[common_index], dict(zip(policies, np.array(grid)[indices].tolist())), records


def turnover(p, seed, fit, period, steps=32):
    batches = experiment.schedule(p, seed, period, fit, steps, 64)
    assert batches.shape == (steps, 64) and np.isin(batches, fit).all()
    return batches


def calibrate_geo(p, root, balance_digits):
    early, late = calibration_halves(p, root, balance_digits)
    assert not np.intersect1d(p.cal_fit, p.cal_probe).size
    assert min(len(early), len(late)) > 0

    def score(rate):
        costs = np.zeros(len(DIRECTIONS))
        for seed in (7301, 7302, 7303):
            source = geometric(p, seed, rate)
            for batch in turnover(p, seed, early, 0):
                source.step(p.x[batch], p.y[batch], "carry")
            batches = turnover(p, seed, late, 1, 16)
            for i, policy in enumerate(DIRECTIONS):
                branch = fork(source, policy, rate)
                for step, batch in enumerate(batches, 1):
                    branch.step(p.x[batch], p.y[batch], policy)
                    if step in (4, 16):
                        costs[i] += branch.score(p.x, p.y, p.cal_probe)[2] / 6
        return costs

    return choose_rates(DIRECTIONS, score, -4, 4)


def evaluate_geo(p, source, policy, rate, batches, probe, previous, original=None, full=True):
    branch = fork(source, policy, rate)
    counts = {}
    old = {}
    diagnostics = []
    checkpoints = STEPS if full else (0, 4, 16, 32, 64, 128)
    carry32 = None
    for step in range(len(batches)+1):
        if step:
            batch = batches[step-1]
            diagnostics.append(branch.step(p.x[batch], p.y[batch], policy))
        if step in checkpoints:
            correct, n, _, prediction = branch.score(p.x, p.y, probe)
            counts[step] = correct
            if original and step in (0, 4, 16, 32):
                assert correct == int(original[f"cur{step}_correct"])
                assert prediction == original[f"cur{step}_pred"]
        if step in (0, 32, 128):
            old[step] = branch.score(p.x, p.y, previous)[0]
        if step == 32:
            carry32 = deepcopy(branch) if policy == "carry" else None
    forks.geometry(branch)
    if original and policy == "carry":
        reference = deepcopy(source)
        for batch in batches[:32]:
            reference.update(p.x[batch], p.y[batch])
        expected = forks.array_state(reference)
        for field, value in forks.array_state(carry32).items():
            np.testing.assert_allclose(value, expected[field], rtol=1e-12, atol=1e-13)
    return counts, old, np.asarray(diagnostics), carry32


def run_geo(root, name, out, balance_digits):
    p = real(root, name)
    common, tuned, calibration = calibrate_geo(p, root, balance_digits)
    pd.DataFrame(calibration).to_csv(out/"calibration.csv", index=False)
    (out/"rates.json").write_text(json.dumps(dict(common=common, tuned=tuned), indent=2))
    evidence = ASSETS/"evidence"/"matched"
    archive = pd.read_csv(evidence/"branches.csv", dtype=str)
    archive = archive.query("stream == @name")
    records = {(int(row["seed"]), int(row["period"]), row["policy"]): row
               for row in archive.to_dict("records")}
    seeds = sorted({key[0] for key in records})
    assert len(seeds) == 12
    curves, retention, diagnostics = [], [], []

    def measure(source, policy, rate, regime, batches, probe, previous, original=None):
        counts, old, diag, continuation = evaluate_geo(
            p, source, policy, rate, batches, probe, previous, original, regime == "archived"
        )
        key = dict(seed=seed, period=period, regime=regime, policy=policy, rate=rate)
        curves.extend(dict(**key, step=step, correct=count, n=len(probe)) for step, count in counts.items())
        retention.extend(dict(**key, step=step, correct=count, n=len(previous)) for step, count in old.items())
        diagnostics.extend(dict(**key, step=step, cosine=cos, projection_ratio=ratio, active=bool(active), step_norm=norm)
                           for step, (cos, ratio, active, norm) in enumerate(diag, 1))
        return continuation

    with np.load(evidence/"checkpoint_states.npz", allow_pickle=False) as bank:
        for seed in seeds:
            source_new = geometric(p, seed, common)
            for index, (period, fit, probe) in enumerate(p.tasks):
                batches = turnover(p, seed, fit, period, 128)
                assert not np.intersect1d(fit, probe).size
                if index == 0:
                    for batch in batches[:32]:
                        source_new.step(p.x[batch], p.y[batch], "carry")
                    continue
                previous = p.tasks[index-1][2]
                row = records[seed, period, "carry"]
                assert streams.fingerprint(p.row[batches[:32]]) == row["batches"]
                source = clock.restore(p, row, bank)
                source.__class__ = Geometric
                source.head_age = source.tick
                for policy in DIRECTIONS + HEADS:
                    historical = {"carry": "carry", "reset": "reset", "project:0.5": "projected"}.get(policy)
                    # Project activity was persisted by the historical kernel; check prediction hashes.
                    original = records[seed, period, historical] if historical else None
                    measure(source, policy, source.rate, "archived", batches, probe, previous, original)
                for regime, rates in (("common", dict.fromkeys(DIRECTIONS, common)), ("tuned", tuned)):
                    for policy, rate in rates.items():
                        result = measure(source_new, policy, rate, regime, batches, probe, previous)
                        if regime == "common" and policy == "carry":
                            next_source = result
                source_new = next_source
            print(name, seed, flush=True)
    write_results(out, curves, retention, diagnostics)


def full_images(root):
    panel = real(root, panels.MNIST)
    with np.load(root/panels.ARCHIVE, allow_pickle=False) as data:
        images = data["x_train"][panel.row].astype(np.float32) / 255
    for episode, angle in enumerate((0, 0, 30, -30, 45, -45, 0)):
        segment = slice(1000*episode, 1000*(episode+1))
        images[segment] = rotate(images[segment], angle, axes=(1, 2), reshape=False,
                                 order=1, mode="constant", cval=0., prefilter=False)
    assert images.shape == (7000, 28, 28) and np.isfinite(images).all()
    return panel, images.reshape(-1, 784)


def run_mlp(root, out):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p, images = full_images(root)
    inputs, labels = torch.from_numpy(images), torch.from_numpy(p.y.astype(np.int64))
    records = pd.read_csv(ASSETS/"evidence/matched/branches.csv", usecols=["stream", "seed"])
    seeds = sorted(records.loc[records.stream == panels.MNIST, "seed"].unique().tolist())
    assert len(seeds) == 12

    def model(seed):
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))

    def optimizer(network, method, rate):
        if method == "sgd":
            return torch.optim.SGD(network.parameters(), lr=rate, momentum=.9)
        return torch.optim.Adam(network.parameters(), lr=rate)

    def update(network, opt, batch):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(network(inputs[batch]), labels[batch])
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(network, probe):
        logits = network(inputs[probe])
        loss = nn.functional.cross_entropy(logits, labels[probe]).item()
        assert np.isfinite(loss)
        return int((logits.argmax(1) == labels[probe]).sum()), loss

    curves, retention = [], []
    rate_records, selected = [], {}
    for method, low, high in (("sgd", -6, -1), ("adam", -8, -3)):
        def score(rate):
            losses = []
            for seed in (7301, 7302, 7303):
                network = model(seed)
                opt = optimizer(network, method, rate)
                for step, batch in enumerate(turnover(p, seed, p.cal_fit, 0, 16), 1):
                    update(network, opt, batch)
                    if step in (4, 16):
                        losses.append(predict(network, p.cal_probe)[1])
            return [np.mean(losses)]

        rate, _, calibration = choose_rates([method], score, low, high)
        rate_records.extend(calibration)
        selected[method] = rate
        for seed in seeds:
            network = model(seed)
            opt = optimizer(network, method, rate)
            for index, (period, fit, probe) in enumerate(p.tasks):
                assert not np.intersect1d(fit, probe).size
                batches = turnover(p, seed, fit, period, 128)
                if not index:
                    for batch in batches[:32]:
                        update(network, opt, batch)
                    continue
                previous = p.tasks[index-1][2]
                for policy in ("carry", "reset"):
                    branch = deepcopy(network)
                    branch_opt = optimizer(branch, method, rate)
                    if policy == "carry":
                        branch_opt.load_state_dict(deepcopy(opt.state_dict()))
                    key = dict(seed=seed, period=period, regime=method, policy=policy, rate=rate)
                    for step in range(129):
                        if step:
                            update(branch, branch_opt, batches[step-1])
                        if step in STEPS:
                            count, _ = predict(branch, probe)
                            curves.append(dict(**key, step=step, correct=count, n=len(probe)))
                        if step in (0, 32, 128):
                            count, _ = predict(branch, previous)
                            retention.append(dict(**key, step=step, correct=count, n=len(previous)))
                        if policy == "carry" and step == 32:
                            continuation, continuation_opt = deepcopy((branch, branch_opt))
                network, opt = continuation, continuation_opt
            print(method, seed, flush=True)
    pd.DataFrame(rate_records).to_csv(out/"calibration.csv", index=False)
    (out/"rates.json").write_text(json.dumps(selected, indent=2))
    write_results(out, curves, retention, [])


def write_results(out, curves, retention, diagnostics):
    for name, rows in (("curves", curves), ("retention", retention), ("diagnostics", diagnostics)):
        if rows:
            frame = pd.DataFrame(rows)
            assert not frame.duplicated(["seed", "period", "regime", "policy", "step"]).any()
            if "correct" in frame:
                assert ((frame.correct >= 0) & (frame.correct <= frame.n) & (frame.n > 0)).all()
            frame.to_csv(out/f"{name}.csv", index=False)
    (out/"COMPLETE").write_text("All study invariants passed.\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=[*streams.REAL, panels.MNIST, "mlp"])
    parser.add_argument("--data", type=Path, default=HERE.parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--balance-digits", action="store_true",
                        help="split the historical MNIST fit rows within each digit")
    args = parser.parse_args()
    if args.balance_digits and args.study != panels.MNIST:
        parser.error("--balance-digits is only valid for geometric rotated MNIST")
    verify_math()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.study == "mlp":
        run_mlp(args.data, args.output)
    else:
        run_geo(args.data, args.study, args.output, args.balance_digits)


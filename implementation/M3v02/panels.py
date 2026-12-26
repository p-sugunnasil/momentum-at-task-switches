"""Build the registered image episodes and paired synthetic data without test-label access."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import rotate

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "M2v02"))
from streams import Panel, digest, fingerprint, prepare
from generators import REGIMES

REGIMES3 = tuple(REGIMES) + ("class-shock",)
MNIST = "mnist-rotated"
ARCHIVE = "Data/mnist/Origin/keras-v1/mnist.npz"


def image_panel(root: Path, pilot: bool) -> Panel:
    path = root / ARCHIVE
    sha = digest(path)
    assert sha == "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    with np.load(path, allow_pickle=False) as data:
        images, labels = data["x_train"], data["y_train"]
    assert images.shape == (60000, 28, 28) and labels.shape == (60000,)
    rng = np.random.default_rng(931519)
    offset = 700 if pilot else 0
    id_grid = np.stack([rng.permutation(np.flatnonzero(labels == c))[offset:offset+700].reshape(7, 100)
                        for c in range(10)], axis=1)
    angles = (0, 0, -20, 20, -35, 35, 0) if pilot else (0, 0, 30, -30, 45, -45, 0)
    ids = id_grid.reshape(-1)
    indexed = np.arange(len(ids)).reshape(7, 10, 100)
    fits = [g[:, :70].ravel() for g in indexed]
    probes = [g[:, 70:].ravel() for g in indexed]
    assert len(np.unique(ids)) == len(ids) == 7000
    features = []
    for episode, angle in enumerate(angles):
        frame = images[id_grid[episode].ravel()].astype(np.float32) / 255.
        if angle:
            frame = rotate(frame, angle, axes=(1, 2), reshape=False, order=1, mode="constant", cval=0., prefilter=False)
        features.append(frame.reshape(-1, 7, 4, 7, 4).mean((2, 4)).reshape(-1, 49))
    x = np.concatenate(features)
    mean, scale = x[fits[0]].mean(0, dtype=np.float64), x[fits[0]].std(0, dtype=np.float64)
    x = (x - mean) / np.where(scale > 1e-8, scale, 1.)
    x = np.pad(x, ((0, 0), (0, 2))).reshape(-1, 17, 3)
    assert np.isfinite(x).all()
    tasks = [(k, fits[k], probes[k]) for k in range(1, 7)]
    identity = dict(source=sha, angles=angles, role="timing" if pilot else "scientific",
                    ids=ids.tolist(), mean=mean.tolist(), scale=scale.tolist(),
                    tasks=[dict(period=k, fit_n=len(fit), probe_n=len(probe),
                                fit_sha=fingerprint(ids[fit]), probe_sha=fingerprint(ids[probe])) for k, fit, probe in tasks])
    return Panel(MNIST, 0, x, labels[ids], ids, 10, fits[0], probes[0], tasks, sha, identity)


def teacher_panels(seed: int) -> tuple[list[Panel], dict, dict]:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(7, 256, 12)).astype(np.float32)
    axes = rng.normal(size=(4, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    skew = np.zeros((4, 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
    skew -= skew.swapaxes(-1, -2).copy()
    head = rng.normal(size=(12, 4))
    magnitude, noise_sd = rng.uniform(.65, 1.30), rng.uniform(.08, .45)
    noise = noise_sd * rng.normal(size=(7, 256, 4))
    schedule = magnitude * np.array([[0]*7, [0,0,0,1.6,1.6,-1.4,-1.4], np.arange(7)*.30,
                                     [0,0,1.4,0,1.4,0,1.4], [0]*7, [0]*7])
    x = np.broadcast_to(latent, (6, *latent.shape)).copy()
    y = np.empty((6, 7, 256), dtype=np.int8)
    for reg, angles in enumerate(schedule):
        for e, angle in enumerate(angles):
            rot = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)
            signal = np.einsum("nbj,bjk->nbk", latent[e].reshape(-1,4,3), rot)
            logits = np.maximum(signal, 0).reshape(-1, 12)@head + noise[e]
            if reg == 5 and e > 0:
                logits[:, (e-1)%4] += 1.4
            y[reg, e] = logits.argmax(1)
    for e in range(1, 7):
        x[4, e] *= np.roll(np.tile([.20, 1., 3.], 4), e%3)
    assert np.array_equal(y[0], y[4]) and np.all(y[:, 0] == y[0, 0]) and np.isfinite(x).all()
    row = np.arange(7*256)
    panels = [prepare(name, seed, x[i].reshape(-1,12), y[i].ravel(), row, np.repeat(np.arange(7),256),
                      None, 4, fingerprint(y[i])+":"+fingerprint(x[i]), "full", False)
              for i, name in enumerate(REGIMES3)]
    return panels, dict(X=x, y=y), dict(teacher=seed, angle_multiplier=float(magnitude), noise_sd=float(noise_sd))


"""Create independent paired teacher bundles. Run during immutable input staging."""
from pathlib import Path
import json
import hashlib
import numpy as np

REGIMES = ("stationary", "abrupt", "gradual", "recurring", "nuisance")
ARTICLE = "ICLR_methodology"
GENERATION = "M2-v1"


def location(root: Path, teacher: int) -> Path:
    return root / "Data/Synthesis/post-switch-teachers" / ARTICLE / GENERATION / f"Ver{teacher-5200:02d}" / "panel.npz"


def generate(root: Path) -> None:
    for teacher in range(5201, 5209):
        rng = np.random.default_rng(teacher)
        latent = rng.normal(size=(7, 256, 12)).astype(np.float32)
        axes = rng.normal(size=(4, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        skew = np.zeros((4, 3, 3))
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
        skew -= np.swapaxes(skew, 1, 2).copy()
        head = rng.normal(size=(12, 4))
        noise = 0.20 * rng.normal(size=(7, 256, 4))
        observed = np.broadcast_to(latent, (5, *latent.shape)).copy()
        labels = np.zeros((5, 7, 256), dtype=np.int8)
        schedule = np.array([[0]*7, [0,0,0,1.6,1.6,-1.4,-1.4], np.arange(7)*0.30,
                             [0,0,1.4,0,1.4,0,1.4], [0]*7])
        for regime in range(len(REGIMES)):
            for episode, angle in enumerate(schedule[regime]):
                r = np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew@skew)
                signal = np.einsum("nbj,bjk->nbk", latent[episode].reshape(-1,4,3), r)
                logits = np.maximum(signal, 0).reshape(-1,12) @ head + noise[episode]
                labels[regime, episode] = logits.argmax(axis=1)
        for episode in range(1, 7):
            scale = np.roll(np.tile([0.20,1.,3.], 4), episode % 3)
            observed[4, episode] *= scale
        assert np.array_equal(labels[0], labels[4]) and np.isfinite(observed).all()
        target = location(root, teacher)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            np.savez_compressed(target, X=observed, y=labels)
        else:
            with np.load(target, allow_pickle=False) as old:
                if not (np.array_equal(old["X"], observed) and np.array_equal(old["y"], labels)):
                    raise ValueError(f"Prior generation differs: {target}")
        meta = {"teacher_seed":teacher,"regimes":REGIMES,"generation":GENERATION,
                "numpy":np.__version__,"normals":"PCG64","shape":list(observed.shape),
                "sha256":hashlib.sha256(target.read_bytes()).hexdigest()}
        target.with_name("lineage.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[5])

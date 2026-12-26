"""Build full, time-indexed research panels from the pinned public UCI archives.

Run from any directory. Requires Python 3.9+, NumPy and pandas. Verification
uses the existing manifest and never refits, redraws, or downloads observations.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTICLES = ("ICLR_theory", "ICLR_methodology")
GAS = "uci-gas-drift"
AIR = "uci-beijing-air"
RELEASE = {
    GAS: ("uci-224", "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"),
    AIR: ("uci-501", "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"),
}
KEYS = ("X", "y", "period", "time", "site", "row_id")
DTYPES = ("<f4", "i1", "<i2", "<i8", "<i2", "<i8")
SITES = "Aotizhongxin Changping Dingling Dongsi Guanyuan Gucheng Huairou Nongzhanguan Shunyi Tiantan Wanliu Wanshouxigong".split()
MET = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
COMPASS = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()
SIN = np.array([0, .382683432365, .707106781187, .923879532511, 1, .923879532511, .707106781187, .382683432365, 0, -.382683432365, -.707106781187, -.923879532511, -1, -.923879532511, -.707106781187, -.382683432365], dtype="<f4")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def archive_path(dataset):
    release, expected = RELEASE[dataset]
    path = ROOT / "Data" / dataset / "Origin" / release / "release.zip"
    if digest(path) != expected:
        raise ValueError(f"Archive hash mismatch: {path}")
    return path


def panel_path(dataset, article):
    return ROOT / "Data" / dataset / "Processed" / article / "panel-v1" / "panel.npz"


def gas_panel(archive):
    batches = []
    months = [[1, 2], [3, 4, 8, 9, 10], [11, 12, 13], [14, 15], [16], [17, 18, 19, 20], [21], [22, 23], [24, 30], [36]]
    counts = []
    with ZipFile(archive) as release:
        assert release.testzip() is None
        assert sorted(x for x in release.namelist() if x.endswith(".dat")) == sorted(f"Dataset/batch{i}.dat" for i in range(1, 11))
        for period in range(1, 11):
            payload = release.read(f"Dataset/batch{period}.dat").decode("ascii")
            fields = np.fromstring(payload.replace(":", " "), sep=" ").reshape(-1, 257)
            assert np.all(fields[:, 1::2] == np.arange(1, 129))
            X, labels = fields[:, 2::2], fields[:, 0]
            assert np.isfinite(X).all() and np.all(np.isin(labels, np.arange(1, 7)))
            n = len(X)
            stamp = np.full(n, period)
            batches.append((X, labels - 1, stamp, stamp, np.zeros(n), 100000 * period + np.arange(1, n + 1)))
            counts.append({"period": period, "source_months": months[period - 1], "raw": n, "kept": n})
    return tuple(np.concatenate(parts) for parts in zip(*batches)), {
        "raw_rows": sum(x["raw"] for x in counts), "period_counts": counts, "excluded": 0,
        "features": [f"uci_feature_{i}" for i in range(1, 129)],
        "class_by_y": ["ethanol", "ethylene", "ammonia", "acetaldehyde", "acetone", "toluene"],
        "time_definition": "Batch ID only. Within-batch source rows have no verified temporal resolution.",
        "row_id_definition": "100000 * provider_batch + one_based_source_line",
        "site_definition": "0 for the single array; 16 sensing elements contribute features.",
        "missing_policy": "Every row must contain all 128 numbered finite features and an integer provider label 1 through 6.",
    }


def beijing_panel(archive):
    blocks, diagnostics = [], []
    required = MET + ["wd", "PM2.5"]
    missing = dict.fromkeys(required, 0)
    missing_patterns = {}
    counts = np.zeros((16, 2), dtype=np.int64)
    with ZipFile(archive) as outer:
        assert outer.testzip() is None
        with ZipFile(io.BytesIO(outer.read("PRSA2017_Data_20130301-20170228.zip"))) as release:
            assert release.testzip() is None
            prefix = "PRSA_Data_20130301-20170228/PRSA_Data_"
            names = [f"{prefix}{site}_20130301-20170228.csv" for site in SITES]
            assert sorted(n for n in release.namelist() if n.endswith(".csv")) == sorted(names)
            for site_id, (site, name) in enumerate(zip(SITES, names)):
                with release.open(name) as f:
                    table = pd.read_csv(f, usecols=required + ["No", "station", "year", "month", "day", "hour"])
                assert np.all(table.station == site) and len(table) == 35064
                ts = pd.to_datetime(table[["year", "month", "day", "hour"]]).to_numpy(dtype="datetime64[h]")
                times = (ts - np.datetime64("2013-03-01T00", "h")).astype(np.int64)
                assert np.array_equal(times, np.arange(35064)) and np.array_equal(table.No, times + 1)
                months = (table.year.to_numpy() - 2013) * 12 + table.month.to_numpy() - 3
                periods = 1 + months // 3
                nulls = table[required].isna()
                for field, count in nulls.sum().items():
                    missing[field] += int(count)
                patterns, freq = np.unique(nulls.to_numpy().astype("i2") @ (2 ** np.arange(len(required))), return_counts=True)
                for pattern, count in zip(patterns, freq):
                    missing_patterns[int(pattern)] = missing_patterns.get(int(pattern), 0) + int(count)
                good = ~nulls.any(axis=1).to_numpy()
                kept = table.loc[good]
                dirs = kept.wd.map(dict(zip(COMPASS, range(16)))).to_numpy()
                assert np.isfinite(dirs).all()
                direction = dirs.astype(np.intp)
                X = np.column_stack((kept[MET].to_numpy(), SIN[direction], SIN[(direction + 4) % 16]))
                pm = kept["PM2.5"].to_numpy()
                assert np.isfinite(X).all() and np.isfinite(pm).all() and np.all(pm >= 0)
                t = times[good]
                blocks.append((X, pm > 75, periods[good], t, np.full(len(t), site_id), t * len(SITES) + site_id))
                counts[:, 0] += np.bincount(periods - 1, minlength=16)
                counts[:, 1] += np.bincount(periods[good] - 1, minlength=16)
                diagnostics.append({"site_id": site_id, "site_name": site, "raw": len(table), "kept": len(t)})
    joined = tuple(np.concatenate(parts) for parts in zip(*blocks))
    order = np.argsort(joined[-1], kind="stable")
    dates = pd.date_range("2013-03-01", periods=17, freq="3MS").strftime("%Y-%m-%d").tolist()
    return tuple(a[order] for a in joined), {
        "raw_rows": int(counts[:, 0].sum()), "excluded": int(np.sum(counts[:, 0] - counts[:, 1])),
        "missing_counts_among_all_rows": missing,
        "missing_patterns": {"field_bit_order": required, "mask_count": dict(sorted(missing_patterns.items()))},
        "site_counts": diagnostics,
        "period_counts": [{"period": i + 1, "start_inclusive": dates[i], "end_exclusive": dates[i + 1], "raw": int(a), "kept": int(b)} for i, (a, b) in enumerate(counts)],
        "features": MET + ["sin(wd_clockwise_from_north)", "cos(wd_clockwise_from_north)"],
        "class_by_y": ["current PM2.5 <= 75 micrograms/m3", "current PM2.5 > 75 micrograms/m3"],
        "time_definition": "Elapsed whole hours from 2013-03-01 00:00 in the provider's local calendar; shared across simultaneous station records.",
        "row_id_definition": "12 * time + zero_based_lexicographically_sorted_station_id",
        "site_definition": SITES, "compass_north_clockwise": COMPASS,
        "missing_policy": "Drop station-hour iff PM2.5 or a selected predictor is missing. No interpolation, scaling, imputation, or future measurements used.",
    }


def checked(dataset, values):
    X, y, period, time, site, row_id = values
    assert all(isinstance(a, np.ndarray) for a in values)
    assert [a.dtype for a in values] == [np.dtype(x) for x in DTYPES]
    n, width = X.shape
    assert all(a.shape == (n,) for a in values[1:])
    assert np.isfinite(X).all() and np.all(np.diff(row_id) > 0)
    assert np.all(np.diff(time) >= 0) and np.all(np.diff(period) >= 0)
    if dataset == GAS:
        assert (n, width) == (13910, 128) and np.array_equal(np.unique(y), np.arange(6))
        assert np.array_equal(np.unique(period), np.arange(1, 11)) and np.all(time == period)
        assert np.all(site == 0) and np.all(row_id // 100000 == period)
    else:
        assert width == 7 and 0 < n <= 420768 and np.array_equal(np.unique(y), [0, 1])
        assert np.array_equal(np.unique(period), np.arange(1, 17)) and np.array_equal(np.unique(site), np.arange(12))
        assert np.array_equal(row_id, time * 12 + site) and np.max(np.abs(np.sum(X[:, -2:] ** 2, axis=1) - 1)) < 2e-7
    return {k: {"dtype": a.dtype.str, "shape": list(a.shape), "sha256_c_order": hashlib.sha256(a.tobytes(order="C")).hexdigest()} for k, a in zip(KEYS, values)}



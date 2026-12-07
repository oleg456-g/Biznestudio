"""Estimate a three-day stock target from the history available before each order."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2, vq


LAGS = (1, 2, 3, 7, 6, 5, 14, 13, 12, 21, 20, 19, 28, 27, 26)
THREE_DAY_STARTS = (3, 7, 14, 21, 28)


def history_features(sales, closing_stock, shops, weekday):
    """Build the same predictors for training and for successive pilot orders."""
    values = {"store": shops, "dow": np.full(len(shops), weekday)}
    for lag in LAGS:
        sold = sales[:, -lag]
        stock = closing_stock[:, -lag]
        valid = np.isfinite(sold) & (sold >= 0) & np.isfinite(stock) & (stock >= 0)
        visible = valid & ((stock > 0) | (sold > 0))
        values[f"sales_lag{lag}"] = np.where(visible, sold, np.nan)
        # 1: some stock left; 2: sold out; 0: empty with no sales; -1: missing.
        values[f"state_lag{lag}"] = np.select(
            [valid & (stock > 0), valid & (sold > 0), valid], [1, 2, 0], default=-1
        )
    for start in THREE_DAY_STARTS:
        values[f"total_lag{start}"] = sum(
            values[f"sales_lag{i}"] for i in range(start, start - 3, -1)
        )
    return pd.DataFrame(values)


def local_mean(history, stock):
    """Baseline: mean units on days with stock at close, multiplied by three."""
    sold = history[:, -14:]
    eligible = np.isfinite(sold) & (sold >= 0) & (stock[:, -14:] > 0)
    return 3 * np.where(eligible, sold, 0).sum(axis=1) / np.maximum(1, eligible.sum(axis=1))


def sales_matrix(frame, columns):
    return np.log1p(np.maximum(0, frame[list(columns)].to_numpy(dtype=float)))


def design_matrix(frame, state):
    amounts = sales_matrix(frame, state["amounts"])
    amounts = np.where(np.isfinite(amounts), amounts, state["fill"])
    amounts = (amounts - state["center"]) / state["scale"]
    availability = frame[list(state["states"])].to_numpy()
    store_flags = frame["store"].to_numpy()[:, None] == state["stores"][None, :]
    phase = frame["dow"].to_numpy() * (2 * np.pi / 7)
    return np.column_stack((
        amounts, .35 * (availability == 0), .35 * (availability == 2),
        .35 * (availability < 0), .3 * store_flags, .3 * np.sin(phase), .3 * np.cos(phase)
    ))


def fit_transform(frame):
    state = {
        "amounts": np.array([c for c in frame if c.startswith(("sales_lag", "total_lag"))]),
        "states": np.array([c for c in frame if c.startswith("state_lag")]),
        "stores": np.unique(frame["store"]),
    }
    amounts = sales_matrix(frame, state["amounts"])
    state["fill"] = np.nan_to_num(np.nanmedian(amounts, axis=0))
    amounts = np.where(np.isfinite(amounts), amounts, state["fill"])
    state["center"] = np.median(amounts, axis=0)
    state["scale"] = np.maximum(1, np.quantile(amounts, .9, axis=0) - np.quantile(amounts, .1, axis=0))
    design = design_matrix(frame, state)
    state["design_center"] = design.mean(axis=0)
    centered = design - state["design_center"]
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    state["axes"] = axes[:5]
    return state, np.ascontiguousarray(centered @ state["axes"].T)


def demand_q95(sold, exact):
    """Product-limit Q95 with integer right-censoring. Fallback: largest observed count."""
    # A sellout of n items establishes demand >= n, so censor just before n.
    event_time = np.where(exact, sold, sold - .5)
    times, idx, counts = np.unique(event_time, return_inverse=True, return_counts=True)
    observed = np.bincount(idx, weights=exact, minlength=len(times))
    at_risk = len(sold) - np.r_[0, np.cumsum(counts[:-1])]
    estimated_cdf = 1 - np.cumprod(1 - observed / at_risk)
    pos = np.searchsorted(estimated_cdf, .95 - 1e-12)
    return times[pos] if pos < len(times) else sold.max()


@dataclass
class Forecast:
    state: dict

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls({name: archive[name] for name in archive.files})

    def save(self, path):
        np.savez_compressed(path, **self.state)

    def predict(self, frame):
        space = (design_matrix(frame, self.state) - self.state["design_center"]) @ self.state["axes"].T
        labels, _ = vq(space, self.state["centers"])
        return self.state["target"][labels]

    @classmethod
    def train(cls, path: Path, first_test_day):
        training = pd.read_csv(path, parse_dates=["date"], dtype={"exact": bool})
        if training.empty or training["date"].isna().any():
            raise ValueError("Missing or invalid training dates.")
        if training["date"].max() + pd.Timedelta(days=2) >= first_test_day:
            raise ValueError("A three-day training label overlaps the pilot.")
        frame = training.drop(columns=["date", "exact", "y"])
        sold = training["y"].to_numpy(dtype=float)
        exact = training["exact"].to_numpy()
        if not np.isfinite(sold).all() or (sold < 0).any():
            raise ValueError("Training sales must be finite and nonnegative.")
        state, space = fit_transform(frame)
        best_loss = np.inf
        for seed in range(42, 48):
            centers, _ = kmeans2(space, 40, iter=80, minit="++", seed=seed, missing="warn")
            labels, distances = vq(space, centers)
            loss = distances @ distances
            if loss < best_loss:
                best_loss, best_centers, best_labels = loss, centers, labels
        state["centers"] = best_centers
        global_target = demand_q95(sold, exact)
        targets = []
        for j in range(len(best_centers)):
            members = best_labels == j
            targets.append(demand_q95(sold[members], exact[members]) if members.any() else global_target)
        state["target"] = np.array(targets)
        return cls(state)

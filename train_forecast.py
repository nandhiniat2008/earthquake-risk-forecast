#!/usr/bin/env python3
"""
Global M5.5+ Earthquake Risk Forecast Pipeline.

Builds a 2x2 degree global grid (16,200 cells) from USGS M5.5+ catalog data
(1990 to present), engineers strictly causal (past-only) temporal and
spherical Gaussian neighbor-smoothed features (~250 km and ~700 km), trains a
HistGradientBoostingClassifier on 2000-2014, evaluates strictly out-of-time on
2018-2025 against a past-average baseline, and exports compact JSON assets for
the interactive Globe.gl visualization.

Note: This is a statistical risk forecast, NOT a prediction of the exact day
or place of any earthquake.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

EARTH_RADIUS_KM = 6371.0
GRID_DEG = 2
N_LAT = 180 // GRID_DEG  # 90
N_LON = 360 // GRID_DEG  # 180
N_CELLS = N_LAT * N_LON  # 16,200

START_YEAR = 1990
TRAIN_START, TRAIN_END = 2000, 2014
TEST_START, TEST_END = 2018, 2025
FORECAST_YEAR = 2026

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"


def load_earthquakes() -> pd.DataFrame:
    """Load and deduplicate the two USGS CSV halves."""
    parts = [
        pd.read_csv(DATA_DIR / "eq_1990_2008.csv"),
        pd.read_csv(DATA_DIR / "eq_2009_2026.csv"),
    ]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["id"]).copy()
    df["time_dt"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time_dt", "latitude", "longitude", "mag"]).copy()
    df["year"] = df["time_dt"].dt.year.astype(int)
    df["lat_idx"] = np.clip(
        np.floor((df["latitude"] + 90.0) / GRID_DEG).astype(int), 0, N_LAT - 1
    )
    df["lon_idx"] = np.clip(
        np.floor(((df["longitude"] + 180.0) % 360.0) / GRID_DEG).astype(int),
        0,
        N_LON - 1,
    )
    df["cell"] = df["lat_idx"] * N_LON + df["lon_idx"]
    df.to_csv(DATA_DIR / "earthquakes_m55_1990_2026.csv", index=False)
    return df


def cell_centers() -> tuple[np.ndarray, np.ndarray]:
    """Return (lat_deg, lon_deg) center arrays of length 16,200."""
    lat_idx = np.repeat(np.arange(N_LAT), N_LON)
    lon_idx = np.tile(np.arange(N_LON), N_LAT)
    lat_deg = -90.0 + (lat_idx + 0.5) * GRID_DEG
    lon_deg = -180.0 + (lon_idx + 0.5) * GRID_DEG
    return lat_deg, lon_deg


def build_spherical_smoother(
    lat_deg: np.ndarray, lon_deg: np.ndarray, sigma_km: float, cutoff_sigmas: float = 3.0
) -> sparse.csr_matrix:
    """
    Build a row-normalized sparse Gaussian smoothing matrix over the 16,200
    cell centers using true 3D unit-sphere chord distances (handles poles and
    the ±180° antimeridian seamlessly).
    """
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    xyz = np.column_stack(
        [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)]
    )
    tree = cKDTree(xyz)
    cutoff_km = min(sigma_km * cutoff_sigmas, np.pi * EARTH_RADIUS_KM)
    chord_cutoff = 2.0 * np.sin(cutoff_km / (2.0 * EARTH_RADIUS_KM))

    pairs = tree.query_pairs(r=chord_cutoff, output_type="ndarray")
    i_idx = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(N_CELLS)])
    j_idx = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(N_CELLS)])

    diff = xyz[i_idx] - xyz[j_idx]
    chord = np.linalg.norm(diff, axis=1)
    arc_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))
    weights = np.exp(-0.5 * (arc_km / sigma_km) ** 2)

    mat = sparse.csr_matrix((weights, (i_idx, j_idx)), shape=(N_CELLS, N_CELLS))
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv = sparse.diags(1.0 / row_sums)
    return (inv @ mat).tocsr()


def build_yearly_counts(df: pd.DataFrame, max_year: int) -> np.ndarray:
    """Return array of shape (max_year - START_YEAR + 1, N_CELLS)."""
    n_years = max_year - START_YEAR + 1
    counts = np.zeros((n_years, N_CELLS), dtype=np.float32)
    sub = df[(df["year"] >= START_YEAR) & (df["year"] <= max_year)]
    yi = sub["year"].to_numpy() - START_YEAR
    ci = sub["cell"].to_numpy()
    np.add.at(counts, (yi, ci), 1.0)
    return counts


FEATURE_NAMES = [
    "avg_so_far",
    "last_1y",
    "last_5y",
    "avg_so_far_250km",
    "last_1y_250km",
    "last_5y_250km",
    "avg_so_far_700km",
    "last_1y_700km",
    "last_5y_700km",
]


def features_for_year(
    counts: np.ndarray,
    year: int,
    w250: sparse.csr_matrix,
    w700: sparse.csr_matrix,
) -> np.ndarray:
    """
    Build (N_CELLS, 9) feature matrix for `year` using STRICTLY earlier years
    (1990 .. year-1). No data from `year` or later is ever touched.
    """
    y_idx = year - START_YEAR
    hist = counts[:y_idx]  # shape (y_idx, N_CELLS), strictly < year
    avg_so_far = hist.mean(axis=0)
    last_1y = hist[-1]
    last_5y = hist[-5:].sum(axis=0) if y_idx >= 5 else hist.sum(axis=0)

    return np.column_stack(
        [
            avg_so_far,
            last_1y,
            last_5y,
            w250.dot(avg_so_far),
            w250.dot(last_1y),
            w250.dot(last_5y),
            w700.dot(avg_so_far),
            w700.dot(last_1y),
            w700.dot(last_5y),
        ]
    ).astype(np.float32)


def top_k_capture(y_true: np.ndarray, scores: np.ndarray, frac: float = 0.05) -> float:
    """Fraction of positive hits captured inside the top `frac` riskiest cells."""
    total_hits = float(y_true.sum())
    if total_hits == 0:
        return 0.0
    k = max(1, int(round(len(scores) * frac)))
    # Break ties deterministically via stable argsort descending
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return float(y_true[top_idx].sum()) / total_hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Loading USGS M5.5+ dataset...")
    df = load_earthquakes()
    print(
        f"   Total unique events: {len(df):,} "
        f"(date range: {df['time_dt'].min().date()} to {df['time_dt'].max().date()})"
    )

    print("2. Building 2x2 degree grid (16,200 cells) and spherical smoothers...")
    lat_deg, lon_deg = cell_centers()
    counts = build_yearly_counts(df, FORECAST_YEAR)
    w250 = build_spherical_smoother(lat_deg, lon_deg, sigma_km=250.0)
    w700 = build_spherical_smoother(lat_deg, lon_deg, sigma_km=700.0)
    print(
        f"   Grid: {N_LAT} x {N_LON} = {N_CELLS:,} cells | "
        f"W_250km nnz={w250.nnz:,} | W_700km nnz={w700.nnz:,}"
    )

    print(f"3. Engineering causal features for training ({TRAIN_START}-{TRAIN_END})...")
    X_train_list, y_train_list = [], []
    for y in range(TRAIN_START, TRAIN_END + 1):
        X_train_list.append(features_for_year(counts, y, w250, w700))
        y_train_list.append((counts[y - START_YEAR] >= 1).astype(np.int8))
    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)
    print(
        f"   Train rows: {len(y_train):,} | positives: {int(y_train.sum()):,} "
        f"({100 * y_train.mean():.2f}%)"
    )

    print("4. Training HistGradientBoostingClassifier (max_iter=90)...")
    model = HistGradientBoostingClassifier(
        max_iter=90,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        random_state=42,
    )
    model.fit(X_train, y_train)

    print(f"5. Evaluating strictly out-of-time on {TEST_START}-{TEST_END}...")
    test_years = list(range(TEST_START, TEST_END + 1))
    per_year = []
    all_y, all_model, all_base, all_s250, all_s700 = [], [], [], [], []
    risk_by_year = {}

    for y in test_years:
        X_y = features_for_year(counts, y, w250, w700)
        y_y = (counts[y - START_YEAR] >= 1).astype(np.int8)
        p_model = model.predict_proba(X_y)[:, 1]
        p_base = X_y[:, 0]  # avg_so_far only
        p_s250 = X_y[:, 3]  # avg_so_far smoothed 250 km
        p_s700 = X_y[:, 6]  # avg_so_far smoothed 700 km

        all_y.append(y_y)
        all_model.append(p_model)
        all_base.append(p_base)
        all_s250.append(p_s250)
        all_s700.append(p_s700)
        risk_by_year[str(y)] = p_model

        per_year.append(
            {
                "year": y,
                "hits": int(y_y.sum()),
                "events": int(counts[y - START_YEAR].sum()),
                "model_auc": round(float(roc_auc_score(y_y, p_model)), 4),
                "baseline_auc": round(float(roc_auc_score(y_y, p_base)), 4),
                "model_top5": round(top_k_capture(y_y, p_model, 0.05), 4),
                "baseline_top5": round(top_k_capture(y_y, p_base, 0.05), 4),
                "smooth250_top5": round(top_k_capture(y_y, p_s250, 0.05), 4),
                "smooth700_top5": round(top_k_capture(y_y, p_s700, 0.05), 4),
            }
        )

    y_test = np.concatenate(all_y)
    p_model_all = np.concatenate(all_model)
    p_base_all = np.concatenate(all_base)
    p_s250_all = np.concatenate(all_s250)
    p_s700_all = np.concatenate(all_s700)

    # Also compute 2026 forecast strictly from 1990-2025
    X_2026 = features_for_year(counts, FORECAST_YEAR, w250, w700)
    y_2026 = (counts[FORECAST_YEAR - START_YEAR] >= 1).astype(np.int8)
    p_2026 = model.predict_proba(X_2026)[:, 1]
    p_2026_base = X_2026[:, 0]
    risk_by_year[str(FORECAST_YEAR)] = p_2026

    # Calibrated baseline probability for Brier score comparison (simple linear map unused; report AUC/PR/Top-k)
    summary = {
        "data": {
            "total_events": int(len(df)),
            "start_date": str(df["time_dt"].min().date()),
            "end_date": str(df["time_dt"].max().date()),
            "grid_deg": GRID_DEG,
            "n_cells": N_CELLS,
            "train_years": f"{TRAIN_START}-{TRAIN_END}",
            "test_years": f"{TEST_START}-{TEST_END}",
            "gap_years": f"{TRAIN_END + 1}-{TEST_START - 1}",
            "train_rows": int(len(y_train)),
            "train_positives": int(y_train.sum()),
            "test_rows": int(len(y_test)),
            "test_positives": int(y_test.sum()),
        },
        "pooled_test_2018_2025": {
            "model_roc_auc": round(float(roc_auc_score(y_test, p_model_all)), 4),
            "baseline_roc_auc": round(float(roc_auc_score(y_test, p_base_all)), 4),
            "smooth250_roc_auc": round(float(roc_auc_score(y_test, p_s250_all)), 4),
            "smooth700_roc_auc": round(float(roc_auc_score(y_test, p_s700_all)), 4),
            "model_pr_auc": round(float(average_precision_score(y_test, p_model_all)), 4),
            "baseline_pr_auc": round(float(average_precision_score(y_test, p_base_all)), 4),
            "model_brier": round(float(brier_score_loss(y_test, p_model_all)), 5),
            "model_top1": round(top_k_capture(y_test, p_model_all, 0.01), 4),
            "baseline_top1": round(top_k_capture(y_test, p_base_all, 0.01), 4),
            "model_top5": round(top_k_capture(y_test, p_model_all, 0.05), 4),
            "baseline_top5": round(top_k_capture(y_test, p_base_all, 0.05), 4),
            "smooth250_top5": round(top_k_capture(y_test, p_s250_all, 0.05), 4),
            "smooth700_top5": round(top_k_capture(y_test, p_s700_all, 0.05), 4),
            "model_top10": round(top_k_capture(y_test, p_model_all, 0.10), 4),
            "baseline_top10": round(top_k_capture(y_test, p_base_all, 0.10), 4),
        },
        "partial_2026_check": {
            "note": "Partial year up to end_date; excluded from 2018-2025 test metrics",
            "hits": int(y_2026.sum()),
            "events": int(counts[FORECAST_YEAR - START_YEAR].sum()),
            "model_roc_auc": round(float(roc_auc_score(y_2026, p_2026)), 4),
            "baseline_roc_auc": round(float(roc_auc_score(y_2026, p_2026_base)), 4),
            "model_top5": round(top_k_capture(y_2026, p_2026, 0.05), 4),
            "baseline_top5": round(top_k_capture(y_2026, p_2026_base, 0.05), 4),
        },
        "per_year": per_year,
    }

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== POOLED TEST RESULTS (2018-2025) ===")
    p = summary["pooled_test_2018_2025"]
    print(f"HistGBT   ROC AUC: {p['model_roc_auc']:.4f} | PR AUC: {p['model_pr_auc']:.4f} | Top-5% capture: {100*p['model_top5']:.2f}%")
    print(f"Baseline  ROC AUC: {p['baseline_roc_auc']:.4f} | PR AUC: {p['baseline_pr_auc']:.4f} | Top-5% capture: {100*p['baseline_top5']:.2f}%")
    print(f"Smooth250 ROC AUC: {p['smooth250_roc_auc']:.4f} | Top-5% capture: {100*p['smooth250_top5']:.2f}%")
    print(f"Smooth700 ROC AUC: {p['smooth700_roc_auc']:.4f} | Top-5% capture: {100*p['smooth700_top5']:.2f}%")
    print(f"Top-1%  Model: {100*p['model_top1']:.2f}% vs Baseline: {100*p['baseline_top1']:.2f}%")
    print(f"Top-10% Model: {100*p['model_top10']:.2f}% vs Baseline: {100*p['baseline_top10']:.2f}%")
    print("\n--- Per-Year Top-5% Capture ---")
    for row in per_year:
        print(
            f"  {row['year']}: hits={row['hits']:3d} | "
            f"Model Top5={100*row['model_top5']:5.1f}% (AUC {row['model_auc']:.3f}) | "
            f"Base Top5={100*row['baseline_top5']:5.1f}% (AUC {row['baseline_auc']:.3f}) | "
            f"S700 Top5={100*row['smooth700_top5']:5.1f}%"
        )

    print("\n6. Exporting compact JSON for Globe.gl visualization...")
    # Union of cells that rank in the top 10% in any test/forecast year (keeps payload tiny while preserving all meaningful risk)
    viz_mask = np.zeros(N_CELLS, dtype=bool)
    for y_str, probs in risk_by_year.items():
        thresh = np.quantile(probs, 0.88)  # top 12%
        viz_mask |= probs >= max(thresh, 0.01)
    cell_indices = np.where(viz_mask)[0]
    print(f"   Selected {len(cell_indices):,} active/risky cells for heatmap overlay.")

    # Format: compact arrays for fast load
    # cells: [[lat, lon], ...]
    # risk: { "2018": [p_0, p_1, ...], ... } rounded to 3 decimals
    # events: { "2018": [[lat, lon, mag, place], ...], ... }
    cells_list = [
        [round(float(lat_deg[i]), 1), round(float(lon_deg[i]), 1)] for i in cell_indices
    ]
    risk_dict = {
        y_str: [round(float(probs[i]), 3) for i in cell_indices]
        for y_str, probs in risk_by_year.items()
    }
    events_dict = {}
    for y in list(range(TEST_START, FORECAST_YEAR + 1)):
        sub = df[df["year"] == y].sort_values("mag", ascending=False)
        events_dict[str(y)] = [
            [
                round(float(r.latitude), 2),
                round(float(r.longitude), 2),
                round(float(r.mag), 1),
                str(r.place) if pd.notna(r.place) else "",
            ]
            for r in sub.itertuples(index=False)
        ]

    viz_payload = {
        "years": [str(y) for y in range(TEST_START, FORECAST_YEAR + 1)],
        "metrics": summary,
        "cells": cells_list,
        "risk": risk_dict,
        "events": events_dict,
    }
    with open(OUT_DIR / "globe_data.json", "w") as f:
        json.dump(viz_payload, f, separators=(",", ":"))
    size_kb = (OUT_DIR / "globe_data.json").stat().st_size / 1024
    print(f"   Wrote outputs/globe_data.json ({size_kb:.1f} KB)")
    print("Done.")


if __name__ == "__main__":
    main()

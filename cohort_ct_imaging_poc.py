"""Simulated 3D-CT completion, harmonisation and robustness PoC for COHORT-CT.

The volumes are mathematical phantoms, not medical images. This script tests
interfaces and metrics only; it does not establish clinical performance.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

SEED = 20260814
N = 72
ROOT = Path(__file__).resolve().parent


def ccc(x: np.ndarray, y: np.ndarray) -> float:
    return float(2 * np.cov(x, y, ddof=0)[0, 1] /
                 (np.var(x) + np.var(y) + (np.mean(x) - np.mean(y)) ** 2 + 1e-12))


def radiomic_proxy(v: np.ndarray) -> float:
    """Stable whole-body first-order feature used only to exercise CCC code."""
    body = v > -500
    return float(v[body].mean() + .15 * v[body].std())


def phantom(rng: np.random.Generator, contrast: bool, kvp: int) -> tuple[np.ndarray, np.ndarray]:
    z, y, x = np.mgrid[-1:1:32j, -1:1:32j, -1:1:32j]
    body = (x*x/0.92**2 + y*y/0.72**2 + z*z/0.92**2) < 1
    lungs = (((x-.32)**2/.27**2 + y*y/.43**2 + z*z/.58**2) < 1) | \
            (((x+.32)**2/.27**2 + y*y/.43**2 + z*z/.58**2) < 1)
    cx, cy, cz = rng.choice([-.32, .32]), rng.uniform(-.12, .12), rng.uniform(-.30, .30)
    rad = rng.uniform(.08, .18)
    lesion = ((x-cx)**2 + (y-cy)**2 + (z-cz)**2) < rad**2
    vol = np.full((32, 32, 32), -1000., dtype=np.float32)
    body_offset = rng.uniform(-25, 25)
    vol[body] = 35. + body_offset; vol[lungs] = -760. + body_offset
    vol[lesion & lungs] = (55. if contrast else 25.) + body_offset
    kvp_shift = {100: 24., 120: 0., 140: -18.}[kvp]
    vol[body] += kvp_shift
    vol += rng.normal(0, 9, vol.shape)
    return vol, lesion & lungs


def main() -> None:
    rng = np.random.default_rng(SEED)
    kvps = rng.choice([100, 120, 140], N, p=[.25, .5, .25])
    non, con, masks = [], [], []
    for k in kvps:
        state = rng.bit_generator.state
        a, m = phantom(rng, False, int(k))
        rng.bit_generator.state = state
        b, _ = phantom(rng, True, int(k))
        b = b + rng.normal(0, 7, b.shape)
        non.append(a); con.append(b); masks.append(m)
    non, con, masks = np.stack(non), np.stack(con), np.stack(masks)

    # Lightweight conditional completion baseline: learn lesion enhancement
    # from paired phantoms and apply it to a held-out 20% split.
    split = int(.8 * N)
    train_delta = np.mean([(con[i][masks[i]] - non[i][masks[i]]).mean() for i in range(split)])
    nrmse = []
    for i in range(split, N):
        pred = non[i].copy(); pred[masks[i]] += train_delta
        body = non[i] > -500
        rmse = np.sqrt(np.mean((pred[body] - con[i][body])**2))
        nrmse.append(rmse / 1300.)
    completion_rate = float(np.mean(np.array(nrmse) <= .02))

    ent_before = np.array([radiomic_proxy(v) for v in non])
    corrected = non.copy()
    for i, k in enumerate(kvps): corrected[i][corrected[i] > -500] -= {100: 24., 120: 0., 140: -18.}[int(k)]
    ent_after = np.array([radiomic_proxy(v) for v in corrected])
    wd_before = np.mean([wasserstein_distance(ent_before[kvps == k], ent_before) for k in [100,120,140]])
    wd_after = np.mean([wasserstein_distance(ent_after[kvps == k], ent_after) for k in [100,120,140]])
    harmonisation = float(100 * (wd_before - wd_after) / wd_before)

    robustness = {}
    for sigma in [5, 10, 20]:
        pert = corrected + rng.normal(0, sigma, corrected.shape)
        robustness[str(sigma)] = ccc(ent_after, np.array([radiomic_proxy(v) for v in pert]))

    result = {
        "scope": "mathematical 3D phantoms only; no medical or challenge images",
        "seed": SEED, "phantom_volumes": N, "shape": [32,32,32],
        "held_out_imaging_completion_rate": completion_rate,
        "mean_held_out_nrmse": float(np.mean(nrmse)),
        "kvp_wasserstein_variability_reduction_pct": harmonisation,
        "radiomic_proxy_ccc_by_noise_hu": robustness,
    }
    (ROOT / "cohort_ct_imaging_poc_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()

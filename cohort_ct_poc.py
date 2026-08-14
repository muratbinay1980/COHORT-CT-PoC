"""COHORT-CT reproducible simulated-data proof of concept.

No patient or challenge data are used. The script demonstrates the proposed
evaluation plumbing on a deterministic synthetic thoracic-oncology cohort.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20260814
N = 1088
OUT = Path(__file__).resolve().parent


def make_reference(rng: np.random.Generator) -> pd.DataFrame:
    sex = rng.choice(["Female", "Male"], N, p=[0.32, 0.68])
    age = np.clip(rng.normal(64 + (sex == "Male") * 1.7, 10.5, N), 35, 88)
    location = rng.choice(["Upper", "Lower", "Central"], N, p=[0.56, 0.31, 0.13])
    stage = rng.choice(["I-II", "III", "IV"], N, p=[0.34, 0.38, 0.28])
    smoking_p = np.clip(0.48 + 0.17 * (sex == "Male") + 0.08 * (age > 70), 0, 0.92)
    smoking = np.where(rng.random(N) < smoking_p, "Ever", "Never")
    kvp = rng.choice([100, 120, 140], N, p=[0.20, 0.62, 0.18])
    entropy = (
        5.15 + 0.0035 * (age - 60) + 0.11 * (stage == "IV")
        + 0.20 * (kvp == 100) - 0.16 * (kvp == 140) + rng.normal(0, 0.16, N)
    )
    tumour_mm = np.clip(
        23 + 10 * (stage == "III") + 23 * (stage == "IV")
        + 3 * (location == "Central") + rng.normal(0, 7, N), 5, 95
    )
    return pd.DataFrame({
        "sex": sex, "age": age, "tumour_location": location, "stage": stage,
        "smoking": smoking, "kvp": kvp, "tumour_mm": tumour_mm,
        "glcm_entropy": entropy,
    })


def generative_sample(df: pd.DataFrame, rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Mixed-type empirical kernel baseline: resample coherent records, then
    # perturb continuous attributes. It is intentionally lightweight and is
    # replaced by conditional diffusion in the proposed Advance work.
    result = df.sample(n=n, replace=True, random_state=SEED).reset_index(drop=True).copy()
    result["age"] += rng.normal(0, 1.2, n)
    result["tumour_mm"] += rng.normal(0, 1.8, n)
    result["glcm_entropy"] += rng.normal(0, .025, n)
    result["age"] = result["age"].clip(35, 88)
    result["tumour_mm"] = result["tumour_mm"].clip(5, 95)
    return result


def balanced_cohort(syn: pd.DataFrame, rng: np.random.Generator, n: int) -> pd.DataFrame:
    groups = [(s, a) for s in ["Female", "Male"] for a in ["35-59", "60-69", "70+"]]
    tmp = syn.copy()
    tmp["age_band"] = pd.cut(tmp.age, [34, 59, 69, 100], labels=["35-59", "60-69", "70+"])
    each = n // len(groups)
    pieces = []
    for sex, age_band in groups:
        pool = tmp[(tmp.sex == sex) & (tmp.age_band == age_band)]
        pieces.append(pool.sample(each, replace=len(pool) < each, random_state=int(rng.integers(1e9))))
    result = pd.concat(pieces, ignore_index=True).drop(columns="age_band")
    return result.sample(frac=1, random_state=SEED).reset_index(drop=True)


def imbalance_ratio(df: pd.DataFrame) -> float:
    bands = pd.cut(df.age, [34, 59, 69, 100], labels=["35-59", "60-69", "70+"])
    counts = df.assign(age_band=bands).groupby(["sex", "age_band"], observed=False).size()
    return float(counts.max() / counts.min())


def completion_scores(df: pd.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    test = rng.choice(df.index, size=int(0.20 * len(df)), replace=False)
    train = df.index.difference(test)
    features = ["sex", "age", "tumour_location", "smoking", "kvp", "tumour_mm", "glcm_entropy"]
    cats = ["sex", "tumour_location", "stage", "smoking"]
    clf_cats = ["sex", "tumour_location", "smoking"]
    clf_nums = ["age", "kvp", "tumour_mm", "glcm_entropy"]
    clf_prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), clf_cats),
        ("num", StandardScaler(), clf_nums),
    ])
    clf = Pipeline([("prep", clf_prep), ("model", ExtraTreesClassifier(
        n_estimators=450, min_samples_leaf=2, random_state=SEED, class_weight="balanced"))])
    clf.fit(df.loc[train, features], df.loc[train, "stage"])
    acc = accuracy_score(df.loc[test, "stage"], clf.predict(df.loc[test, features]))

    reg_features = ["sex", "age", "tumour_location", "stage", "smoking", "kvp", "glcm_entropy"]
    reg_prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("num", StandardScaler(), ["age", "kvp", "glcm_entropy"]),
    ])
    reg = Pipeline([("prep", reg_prep), ("model", ExtraTreesRegressor(
        n_estimators=450, min_samples_leaf=2, random_state=SEED))])
    reg.fit(df.loc[train, reg_features], df.loc[train, "tumour_mm"])
    pred = reg.predict(df.loc[test, reg_features])
    mae = mean_absolute_error(df.loc[test, "tumour_mm"], pred)
    baseline = mean_absolute_error(df.loc[test, "tumour_mm"],
                                   np.full(len(test), df.loc[train, "tumour_mm"].median()))
    return float(acc), float(mae), float(100 * (baseline - mae) / baseline)


def main() -> None:
    rng = np.random.default_rng(SEED)
    real = make_reference(rng)
    strata = real["sex"].astype(str) + "|" + real["stage"].astype(str)
    train_idx, hold_idx = train_test_split(real.index, test_size=.20, random_state=SEED, stratify=strata)
    train, hold = real.loc[train_idx], real.loc[hold_idx]
    syn = generative_sample(train, rng, 6000)
    balanced = balanced_cohort(syn, rng, len(hold))

    continuous = ["age", "tumour_mm", "glcm_entropy"]
    ks = {c: float(ks_2samp(hold[c], syn[c]).statistic) for c in continuous}
    cats = ["sex", "tumour_location", "stage", "smoking", "kvp"]
    prevalence = {}
    for c in cats:
        a = hold[c].value_counts(normalize=True)
        b = syn[c].value_counts(normalize=True)
        prevalence[c] = float(max(abs(a.get(v, 0) - b.get(v, 0)) for v in set(a.index) | set(b.index)))

    before, after = imbalance_ratio(hold), imbalance_ratio(balanced)
    reduction = 100 * (before - after) / before
    acc, mae, mae_gain = completion_scores(real, rng)

    wd_before = np.mean([
        wasserstein_distance(real.loc[real.kvp == k, "glcm_entropy"], real.glcm_entropy)
        for k in [100, 120, 140]
    ])
    adjusted = real.glcm_entropy.copy()
    for k in [100, 120, 140]:
        ix = real.kvp == k
        adjusted.loc[ix] = real.loc[ix, "glcm_entropy"] - real.loc[ix, "glcm_entropy"].mean() + real.glcm_entropy.mean()
    wd_after = np.mean([
        wasserstein_distance(adjusted[real.kvp == k], adjusted)
        for k in [100, 120, 140]
    ])
    harmonisation_gain = 100 * (wd_before - wd_after) / wd_before

    results = {
        "scope": "simulated-data technical proof of concept; no patient or challenge data",
        "seed": SEED, "reference_n": N, "training_n": len(train), "holdout_n": len(hold),
        "ks": ks, "ks_pass_rate_le_0_10": float(np.mean(np.array(list(ks.values())) <= 0.10)),
        "categorical_max_prevalence_difference": prevalence,
        "categorical_pass_rate_le_0_05": float(np.mean(np.array(list(prevalence.values())) <= 0.05)),
        "imbalance_ratio_before": before, "imbalance_ratio_after": after,
        "imbalance_reduction_pct": reduction,
        "masked_stage_accuracy": acc, "tumour_size_mae_mm": mae,
        "mae_improvement_vs_median_pct": mae_gain,
        "radiomic_wasserstein_before": wd_before, "radiomic_wasserstein_after": wd_after,
        "harmonisation_variability_reduction_pct": harmonisation_gain,
    }
    (OUT / "cohort_ct_poc_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    real.to_csv(OUT / "cohort_ct_simulated_reference.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

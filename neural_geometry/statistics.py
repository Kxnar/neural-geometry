"""Geometry is the independent unit. Seeds are repeated measurements."""

import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def mixed(panel):
    """Balanced random-intercept REML for candidate minus reference by seed."""
    n, k = panel.shape
    if n < 2 or k < 2:
        return None
    between = k * panel.mean(1).var(ddof=1)
    within = panel.var(axis=1, ddof=1).mean()
    geometry = max(0.0, (between - within) / k)
    if between < within:  # constrained REML at zero random variance
        within = ((n - 1) * between + n * (k - 1) * within) / (n * k - 1)
    return {
        "fixed_difference": float(panel.mean()),
        "geometry_variance": float(geometry),
        "residual_variance": float(within),
        "fixed_se": float(np.sqrt((geometry + within / k) / n)),
    }


def paired(panel, draws, seed):
    n = len(panel)
    if not n:
        return {"n": 0}
    panel = np.asarray(panel, dtype=float)
    x = panel.mean(1)
    out = {
        "n": n,
        "difference": float(x.mean()),
        "win_fraction": float((x < 0).mean()),
        "mixed": mixed(panel),
    }
    if n < 2:
        return out
    rng = np.random.default_rng(seed)
    boot = [rng.choice(x, n).mean() for _ in range(draws)]
    exact = n <= 15
    signs = (
        itertools.product((-1, 1), repeat=n)
        if exact
        else (rng.choice([-1, 1], n) for _ in range(draws))
    )
    observed = abs(x.sum())
    hits = sum(int(abs((x * s).sum()) >= observed) for s in signs)
    sd = x.std(ddof=1)
    return dict(
        out,
        ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
        dz=float(x.mean() / sd) if sd else None,
        permutation="exact" if exact else "monte_carlo",
        p=hits / 2**n if exact else (1 + hits) / (1 + draws),
    )


def holm(rows):
    high = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r.get("p", 1.0))):
        high = max(high, min(1.0, (len(rows) - i) * row.get("p", 1.0)))
        if "p" in row:
            row["p_holm"] = high


def logistic(x, y):
    # Ridge slope penalty; intercept is unpenalized.
    def objective(w):
        z = x @ w
        grad = x.T @ (expit(z) - y)
        grad[1:] += w[1:]
        return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * w[1:] @ w[1:], grad

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    return result.x if result.success else None


def failure_model(rows):
    parts = [
        [r for r in rows if r["split"] == s]
        for s in ("train", "calibration", "validation")
    ]
    train, cal, test = parts
    ids = [{r["geometry_id"] for r in part} for part in parts]
    if any(a & b for a, b in itertools.combinations(ids, 2)):
        raise ValueError("geometry leakage")
    if not all(parts) or any(
        len({r["failed"] for r in part}) < 2 for part in (train, cal)
    ):
        return {"status": "insufficient_data"}
    levels = [
        (key, value)
        for key in ("family", "method")
        for value in sorted({r[key] for r in train})
    ]

    def design(part):
        return np.array(
            [
                [
                    1,
                    np.log2(r["budget_bytes"]) - 12,
                    r["feature"] * 10,
                    r["radius"] * 2,
                    *(r[k] == v for k, v in levels),
                ]
                for r in part
            ]
        )

    y = [np.array([float(r["failed"]) for r in part]) for part in parts]
    w = logistic(design(train), y[0])
    if w is None:
        return {"status": "fit_failed"}

    def platt(part):
        return np.column_stack((np.ones(len(part)), design(part) @ w))

    scale = logistic(platt(cal), y[1])
    if scale is None:
        return {"status": "calibration_failed"}
    prob = expit(platt(test) @ scale)
    bins = []
    for i in range(10):
        mask = np.minimum((10 * prob).astype(int), 9) == i
        if mask.any():
            bins.append(
                {
                    "bin": i,
                    "n": int(mask.sum()),
                    "predicted": float(prob[mask].mean()),
                    "observed": float(y[2][mask].mean()),
                }
            )
    return {
        "status": "ok",
        "features": ["intercept", "log2_bytes_minus_12", "feature_x10", "radius_x2"]
        + [f"{k}={v}" for k, v in levels],
        "weights": w.tolist(),
        "platt": scale.tolist(),
        "validation_n": len(test),
        "brier": float(np.mean((prob - y[2]) ** 2)),
        "bins": bins,
        "ece": sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in bins)
        / len(test),
    }


def analyze(rows, c):
    validation = [r for r in rows if r["split"] == "validation"]
    ref, *methods = c["methods"]
    contrasts = []
    for kind, budget in itertools.product(
        sorted({r["label_kind"] for r in validation}), c["budgets"]
    ):
        group = [
            r
            for r in validation
            if r["label_kind"] == kind and r["budget_bytes"] == budget
        ]
        ids = sorted({r["geometry_id"] for r in group})
        lookup = {(r["geometry_id"], r["seed"], r["method"]): r for r in group}
        for method in methods:
            panel = []
            failures = []
            for g in ids:
                pairs = [(lookup[g, s, method], lookup[g, s, ref]) for s in c["seeds"]]
                failures.append([int(a["failed"]) - int(b["failed"]) for a, b in pairs])
                if all(a["status"] == b["status"] == "ok" for a, b in pairs):
                    panel.append([a["rms"] - b["rms"] for a, b in pairs])
            contrasts.append(
                dict(
                    method=method,
                    reference=ref,
                    label_kind=kind,
                    budget_bytes=budget,
                    excluded=len(ids) - len(panel),
                    failure_rate_difference=float(np.mean(failures)),
                    **paired(panel, c["draws"], c["seed"]),
                )
            )
    holm(contrasts)
    return {
        "contrasts": contrasts,
        "failure_model": failure_model(rows),
        "attempts": len(rows),
        "failures": sum(r["failed"] for r in rows),
    }

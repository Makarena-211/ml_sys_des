"""Student starter. Positive delta means lower Brier loss for candidate B."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
SLICE_COLUMNS = ["account_group", "region", "payment_method", "category",
                 ("account_group", "payment_method")]


def _arrays(y, *scores):
    arrays = [np.asarray(a, dtype=float) for a in (y, *scores)]
    if any(a.ndim != 1 or len(a) == 0 for a in arrays):
        raise ValueError("Expected nonempty 1D arrays")
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Arrays must have equal lengths")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Values must be finite")
    if not np.isin(arrays[0], [0, 1]).all():
        raise ValueError("Labels must be binary")
    if any(((a < 0) | (a > 1)).any() for a in arrays[1:]):
        raise ValueError("Probabilities must be in [0, 1]")
    return arrays


def brier(y, p):
    """Binary mean squared probability error; lower is better."""
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))


def paired_bootstrap(y, score_a, score_b, metric, n_boot=1999, seed=2026):
    """Return {delta, low, high}; delta=metric(A)-metric(B), lower loss wins.

    All three arrays use the SAME resampled indices, with replacement.
    Bounds: 2.5% and 97.5% linear quantiles (percentile interval).
    metric(y, p) must be a finite scalar loss, defined for one-class samples.
    Invalid arrays, noninteger n_boot or n_boot < 100 raise ValueError.
    """
    y, a, b = _arrays(y, score_a, score_b)
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 100:
        raise ValueError("n_boot must be an integer >= 100")

    def difference(indices):
        result = float(metric(y[indices], a[indices]) - metric(y[indices], b[indices]))
        if not math.isfinite(result):
            raise ValueError("metric must return a finite scalar")
        return result

    point = difference(slice(None))
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        samples[i] = difference(rng.integers(0, len(y), len(y)))
    low, high = np.quantile(samples, [0.025, 0.975])
    return {"delta": point, "low": float(low), "high": float(high)}


def adjust(p_values, method="bonferroni"):
    """Return corrected p-values in input order; NaN stays NaN and is excluded.

    Implement Bonferroni: min(m*p, 1). Accept an empty 1D vector.
    method != 'bonferroni', infinity or values outside [0, 1] -> ValueError.
    """
    if method != "bonferroni":
        raise ValueError("Unknown correction method")
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.isinf(p).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values")
    result = p.copy()
    valid = ~np.isnan(p)
    result[valid] = np.minimum(1, valid.sum() * p[valid])
    return result


def slice_report(frame, slice_columns, min_size, n_boot=1999, seed=2026):
    """One row per observed group; str=one column, tuple=intersection.

    Input columns: returned, score_a, score_b plus non-null group columns.
    Output: slice, n, positives, brier_a, brier_b, delta, low, high, p_value,
    p_adjusted, status. Names: 'col=value & col=value', in tuple order.
    For n < min_size: metrics and tests NaN, status='insufficient_data'.
    Otherwise calculate a 95% paired interval and two-sided approximate
    p-value for zero mean paired Brier-loss difference using a normal CLT
    with sample std ddof=1. Adjust ALL eligible slice p-values as ONE family
    with Bonferroni, including overlaps. status='regression' only if delta<0
    and p_adjusted<0.05; else 'no_regression_evidence'. This is diagnosis,
    not proof of noninferiority. min_size must be an integer >= 2.
    """
    if isinstance(min_size, bool) or not isinstance(min_size, (int, np.integer)) or min_size < 2:
        raise ValueError("min_size must be an integer >= 2")
    _arrays(frame["returned"], frame["score_a"], frame["score_b"])
    records = []
    for spec in slice_columns:
        columns = (spec,) if isinstance(spec, str) else tuple(spec)
        if not columns or frame[list(columns)].isna().any().any():
            raise ValueError("Group columns must be present and non-null")
        group_key = columns[0] if len(columns) == 1 else list(columns)
        for key, group in frame.groupby(group_key, sort=True):
            values = (key,) if len(columns) == 1 else key
            name = " & ".join(f"{col}={value}" for col, value in zip(columns, values))
            row = {"slice": name, "n": len(group), "positives": int(group.returned.sum()),
                   "brier_a": np.nan, "brier_b": np.nan, "delta": np.nan,
                   "low": np.nan, "high": np.nan, "p_value": np.nan,
                   "p_adjusted": np.nan, "status": "insufficient_data"}
            if len(group) >= min_size:
                y, a, b = _arrays(group.returned, group.score_a, group.score_b)
                interval = paired_bootstrap(y, a, b, brier, n_boot, seed)
                row.update({"brier_a": brier(y, a), "brier_b": brier(y, b),
                            "status": "no_regression_evidence", **interval})
                per_order = (y - a) ** 2 - (y - b) ** 2
                se = float(np.std(per_order, ddof=1) / np.sqrt(len(per_order)))
                if se == 0:
                    p_value = 1.0 if interval["delta"] == 0 else 0.0
                else:
                    p_value = math.erfc(abs(interval["delta"] / se) / math.sqrt(2))
                row["p_value"] = p_value
            records.append(row)
    out = pd.DataFrame.from_records(records)
    out["p_adjusted"] = adjust(out.p_value.to_numpy())
    eligible = out.status != "insufficient_data"
    out.loc[eligible, "status"] = "no_regression_evidence"
    out.loc[eligible & (out.delta < 0) & (out.p_adjusted < 0.05), "status"] = "regression"
    return out


def calibration(y, p, n_bins=10):
    """Return {ece, bins: DataFrame(bin, left, right, n, mean_p, fraction)}.

    Equal-width [left,right) bins, last includes p=1. Preserve empty bins
    with n=0 and NaN means. ECE=sum(n/N * abs(mean_p-fraction)), empty=0.
    n_bins must be a positive integer; invalid arrays -> ValueError.
    """
    y, p = _arrays(y, p)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    ids = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    error = 0.0
    for i in range(n_bins):
        mask = ids == i
        count = int(mask.sum())
        mean_p = float(p[mask].mean()) if count else np.nan
        fraction = float(y[mask].mean()) if count else np.nan
        if count:
            error += count / len(y) * abs(mean_p - fraction)
        rows.append({"bin": i, "left": i / n_bins, "right": (i + 1) / n_bins,
                     "n": count, "mean_p": mean_p, "fraction": fraction})
    return {"ece": error, "bins": pd.DataFrame(rows)}


def release_decision(report, rule):
    """Return {release: bool, reasons: list[str]}; equality passes all bounds.

    report={overall: bootstrap dict, slices: slice DataFrame, ece_b: float}.
    rule={min_overall_gain, max_slice_drop, max_ece, mandatory_slices: [names]}.
    Require overall.low >= min_overall_gain and ece_b <= max_ece.
    Each mandatory slice needs finite low >= -max_slice_drop and enough data.
    Missing/insufficient/nonfinite evidence rejects; reasons name each failure.
    Unadjusted 95% slice bounds are used for the prespecified release gate;
    Bonferroni diagnostic status is NOT used to claim noninferiority.
    """
    reasons = []
    low = report["overall"].get("low", np.nan)
    if not np.isfinite(low) or low < rule["min_overall_gain"]:
        reasons.append(f"overall: lower bound {low} is below {rule['min_overall_gain']}")
    ece = report.get("ece_b", np.nan)
    if not np.isfinite(ece) or ece > rule["max_ece"]:
        reasons.append(f"calibration: ECE {ece} exceeds {rule['max_ece']}")
    slices = report["slices"].set_index("slice")
    for name in rule["mandatory_slices"]:
        if name not in slices.index:
            reasons.append(f"{name}: missing slice")
            continue
        row = slices.loc[name]
        if row["status"] == "insufficient_data" or not np.isfinite(row["low"]):
            reasons.append(f"{name}: insufficient data")
        elif row["low"] < -rule["max_slice_drop"]:
            reasons.append(f"{name}: lower bound {row['low']} below {-rule['max_slice_drop']}")
    return {"release": not reasons, "reasons": reasons}


def run(evaluator):
    """Shared executable report builder; evaluator is src or reference module."""
    frame = pd.read_csv(LAB / "data/orders.csv")
    rule = json.loads((LAB / "rule.json").read_text())
    overall = evaluator.paired_bootstrap(frame.returned, frame.score_a,
                                         frame.score_b, brier)
    slices = evaluator.slice_report(frame, SLICE_COLUMNS, min_size=80)
    ca = evaluator.calibration(frame.returned, frame.score_a, 10)
    cb = evaluator.calibration(frame.returned, frame.score_b, 10)
    report = {"overall": overall, "slices": slices, "ece_b": cb["ece"]}
    decision = evaluator.release_decision(report, rule)
    relaxed = evaluator.release_decision(report, {**rule, "mandatory_slices": []})
    summary = {"n": len(frame), "returns": int(frame.returned.sum()),
               "brier_a": brier(frame.returned, frame.score_a),
               "brier_b": brier(frame.returned, frame.score_b),
               "overall": overall, "ece_a": ca["ece"], "ece_b": cb["ece"],
               "decision": decision, "without_mandatory_slice": relaxed}
    prefix = "reference" if Path(evaluator.__file__).parent.name == "reference" else "solution"
    out = LAB / "reports"
    out.mkdir(exist_ok=True)
    (out / f"{prefix}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    slices.to_csv(out / f"{prefix}-slices.csv", index=False, float_format="%.10f")
    for name, cal in [("a", ca), ("b", cb)]:
        cal["bins"].to_csv(out / f"{prefix}-calibration-{name}.csv", index=False,
                           float_format="%.10f")
    print(json.dumps(summary, indent=2))
    print(slices.to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    import sys
    run(sys.modules[__name__])

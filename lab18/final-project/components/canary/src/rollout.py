"""Implement the four functions; tests select this module by default."""
import hashlib
import math

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from contract import Plan, Rules, SCORE_BINS, REVIEW_THRESHOLD


_WINDOW_COLUMNS = {
    "window_id", "request_id", "user_id", "stable_error", "canary_error",
    "stable_latency_ms", "canary_latency_ms", "stable_score", "canary_score",
}


def route(request_id, canary_share):
    """Return 'canary' iff uint64(SHA256(key)[:8], big)/2**64 < share.

    TODO: request_id is the historical argument name; pass a nonempty user_id
    string, NOT the unique order/request ID. Validate finite share in [0, 1].
    Compare the integer hash with share * 2**64; do not use Python hash().
    Membership must be nested as share increases; 0/1 route none/all.
    """
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("a nonempty user key is required")
    if isinstance(canary_share, (bool, np.bool_)) or not isinstance(canary_share, (int, float, np.number)):
        raise ValueError("share must be numeric")
    share = float(canary_share)
    if not math.isfinite(share) or not 0 <= share <= 1:
        raise ValueError("share must be finite and in [0, 1]")
    value = int.from_bytes(hashlib.sha256(request_id.encode("utf-8")).digest()[:8], "big")
    return "canary" if value < share * 2**64 else "stable"


def health(window):
    """Return {'stable': metrics, 'canary': metrics}, including empty groups.

    TODO: long DataFrame columns version, error, latency_ms, score.
    Metrics: n, errors, successes, error_rate, p99_ms, review_rate,
    score_hist (raw counts), psi. p99 uses all rows and linear interpolation;
    review numerator counts successful scores >= 0.1, denominator is n.
    Histogram uses successful scores, SCORE_BINS, half-open bins, final closed.
    Smooth each count with 0.5, normalize, sum (q-p)*log(q/p).
    Stable PSI is 0 if both have successes, otherwise both PSIs are None.
    Empty group: counts/hist 0; rates/p99/psi None. Validate inputs, do not
    silently drop invalid rows. Failed rows may have a missing score only.
    """
    if not isinstance(window, pd.DataFrame):
        raise ValueError("window must be a DataFrame")
    needed = {"version", "error", "latency_ms", "score"}
    if not needed.issubset(window.columns):
        raise ValueError("missing health columns")
    if not set(window["version"].dropna().unique()).issubset({"stable", "canary"}):
        raise ValueError("unknown version")
    if window["version"].isna().any():
        raise ValueError("missing version")
    if not window.empty:
        error = pd.to_numeric(window.error, errors="coerce").to_numpy(dtype=float)
        latency = pd.to_numeric(window.latency_ms, errors="coerce").to_numpy(dtype=float)
        score = pd.to_numeric(window.score, errors="coerce").to_numpy(dtype=float)
        if (not np.isfinite(error).all() or not np.isin(error, (0, 1)).all()
                or not np.isfinite(latency).all() or (latency < 0).any()):
            raise ValueError("invalid error or latency")
        successful = error == 0
        if (not np.isfinite(score[successful]).all()
                or ((score[successful] < 0) | (score[successful] > 1)).any()):
            raise ValueError("invalid successful score")
        present_failed = ~np.isnan(score[~successful])
        failed_score = score[~successful][present_failed]
        if (not np.isfinite(failed_score).all()
                or ((failed_score < 0) | (failed_score > 1)).any()):
            raise ValueError("invalid failed score")

    def blank():
        return {"n": 0, "errors": 0, "successes": 0, "error_rate": None,
                "p99_ms": None, "review_rate": None,
                "score_hist": [0] * (len(SCORE_BINS) - 1), "psi": None}

    result = {name: blank() for name in ("stable", "canary")}
    histograms = {}
    for version in result:
        group = window.loc[window.version == version]
        n = len(group)
        if not n:
            continue
        errors = group.error.to_numpy(dtype=int)
        latency = group.latency_ms.to_numpy(dtype=float)
        score = group.score.to_numpy(dtype=float)
        success = errors == 0
        values = score[success]
        hist = np.histogram(values, bins=np.asarray(SCORE_BINS))[0].astype(int).tolist()
        histograms[version] = hist
        result[version] = {
            "n": n,
            "errors": int(errors.sum()),
            "successes": int(success.sum()),
            "error_rate": float(errors.mean()),
            "p99_ms": float(np.quantile(latency, .99, method="linear")),
            "review_rate": float(np.count_nonzero(values >= REVIEW_THRESHOLD) / n),
            "score_hist": hist,
            "psi": None,
        }
    if result["stable"]["successes"] and result["canary"]["successes"]:
        result["stable"]["psi"] = 0.0
        a = np.asarray(histograms["stable"], dtype=float)
        b = np.asarray(histograms["canary"], dtype=float)
        bins = len(a)
        p = (a + .5) / (a.sum() + .5 * bins)
        q = (b + .5) / (b.sum() + .5 * bins)
        result["canary"]["psi"] = float(np.sum((q - p) * np.log(q / p)))
    return result


def decide(health_stable, health_canary, rules=Rules()):
    """Return decision, reasons (list), error_p, error_alpha in a dict.

    TODO: first require min_samples AND min_successes for BOTH versions.
    Otherwise wait, p=None. Test [[errors_c, successes_c], [errors_s,
    successes_s]] with scipy.stats.fisher_exact(alternative='greater').
    Roll back if error delta > min_error_delta AND p <= alpha/max_looks;
    also roll back if candidate p99/review/PSI exceeds its limit.
    Collect all reasons (error_rate, latency_p99, review_rate, score_psi).
    Equality with operational limits passes. No violation -> continue
    with reason checks_passed. NaN/missing required metrics -> wait.
    """
    stable, canary = health_stable, health_canary
    counts = ("n", "errors", "successes")
    if (not isinstance(stable, dict) or not isinstance(canary, dict)
            or any(not isinstance(h, dict) for h in (stable, canary))):
        return {"decision": "wait", "reasons": ["missing_metrics"],
                "error_p": None, "error_alpha": rules.alpha / rules.max_looks}
    try:
        ns, nc = (stable["n"], canary["n"])
        ss, sc = (stable["successes"], canary["successes"])
        es, ec = (stable["errors"], canary["errors"])
        valid_counts = all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
                           and v >= 0 for v in (ns, nc, ss, sc, es, ec))
    except (KeyError, TypeError):
        valid_counts = False
        ns = nc = ss = sc = es = ec = 0
    alpha = rules.alpha / rules.max_looks
    if not valid_counts:
        return {"decision": "wait", "reasons": ["missing_metrics"],
                "error_p": None, "error_alpha": alpha}
    if (ns < rules.min_samples or nc < rules.min_samples
            or ss < rules.min_successes or sc < rules.min_successes):
        return {"decision": "wait", "reasons": ["insufficient_data"],
                "error_p": None, "error_alpha": alpha}
    try:
        required = (stable["error_rate"], canary["error_rate"], stable["p99_ms"],
                    canary["p99_ms"], canary["review_rate"], canary["psi"])
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
               or not math.isfinite(float(v)) for v in required):
            raise ValueError
        vals = [float(v) for v in required]
        if (not 0 <= vals[0] <= 1 or not 0 <= vals[1] <= 1 or vals[2] < 0 or vals[3] < 0
                or not 0 <= vals[4] <= 1 or vals[5] < 0
                or es > ns or ec > nc or ss != ns - es or sc != nc - ec):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return {"decision": "wait", "reasons": ["missing_metrics"],
                "error_p": None, "error_alpha": alpha}
    table = [[ec, sc], [es, ss]]
    try:
        p_value = float(fisher_exact(table, alternative="greater").pvalue)
    except (ValueError, FloatingPointError):
        return {"decision": "wait", "reasons": ["missing_metrics"],
                "error_p": None, "error_alpha": alpha}
    reasons = []
    if vals[1] - vals[0] > rules.min_error_delta and p_value <= alpha:
        reasons.append("error_rate")
    if vals[3] > rules.max_p99_ms:
        reasons.append("latency_p99")
    if vals[4] > rules.max_review_rate:
        reasons.append("review_rate")
    if vals[5] > rules.max_psi:
        reasons.append("score_psi")
    return {"decision": "rollback" if reasons else "continue",
            "reasons": reasons or ["checks_passed"],
            "error_p": p_value, "error_alpha": alpha}


def run_rollout(stream, plan=Plan()):
    """Return status, active_share, journal; consume at most plan's budget.

    TODO: stream yields wide potential-outcome frames (see README).
    Route by user_id, then build long actual version rows; at share=1 add
    stable shadow rows for the same requests. Check health every window.
    Rollback takes priority over hold and immediately sets share=0, stops.
    Advance only after hold_windows CONSECUTIVE sufficient passing windows;
    reset the streak on wait, reset it at each step, never pool steps.
    Healthy but still holding -> journal decision wait, reason hold_duration.
    Exhausted per-step budget -> paused/hold_timeout, EOF -> paused/stream_end.
    Complete only after holding at 100%. Journal schema is in README.
    Reject duplicate request/user IDs (within/across windows), nonincreasing
    window IDs, empty frames, missing columns and malformed outcomes.
    Do not consume any later windows after rollback or completion.
    """
    if not isinstance(plan, Plan):
        raise ValueError("plan must be a Plan")
    required = _WINDOW_COLUMNS
    journal = []
    active_share = plan.shares[0]
    seen_requests, seen_users = set(), set()
    last_window = None
    step = 0
    used = 0
    streak = 0
    iterator = iter(stream)

    def event(window_id, share, stable_health, canary_health, decision, reasons,
              error_p=None, error_alpha=plan.rules.alpha / plan.rules.max_looks):
        return {"window_id": window_id, "share": share,
                "stable": stable_health, "canary": canary_health,
                "decision": decision, "reasons": list(reasons),
                "error_p": error_p, "error_alpha": error_alpha}

    while True:
        try:
            potential = next(iterator)
        except StopIteration:
            journal.append(event(last_window, active_share, None, None,
                                 "paused", ["stream_end"]))
            return {"status": "paused", "active_share": active_share, "journal": journal}
        if not isinstance(potential, pd.DataFrame) or potential.empty or not required.issubset(potential.columns):
            raise ValueError("empty window or missing columns")
        ids = potential["request_id"]
        users = potential["user_id"]
        if (ids.isna().any() or users.isna().any()
                or any(not isinstance(x, str) or not x for x in ids)
                or any(not isinstance(x, str) or not x for x in users)
                or ids.duplicated().any() or users.duplicated().any()
                or seen_requests.intersection(ids) or seen_users.intersection(users)):
            raise ValueError("duplicate or invalid request/user ID")
        if potential.window_id.isna().any() or potential.window_id.nunique() != 1:
            raise ValueError("window must have one ID")
        window_id = potential.window_id.iloc[0]
        if isinstance(window_id, (bool, np.bool_)) or not isinstance(window_id, (int, np.integer)):
            raise ValueError("window ID must be an integer")
        if last_window is not None and window_id <= last_window:
            raise ValueError("window IDs must increase")
        window_id = int(window_id)
        for version in ("stable", "canary"):
            err = pd.to_numeric(potential[f"{version}_error"], errors="coerce").to_numpy(dtype=float)
            latency = pd.to_numeric(potential[f"{version}_latency_ms"], errors="coerce").to_numpy(dtype=float)
            score = pd.to_numeric(potential[f"{version}_score"], errors="coerce").to_numpy(dtype=float)
            if (not np.isfinite(err).all() or not np.isin(err, (0, 1)).all()
                    or not np.isfinite(latency).all() or (latency < 0).any()):
                raise ValueError("corrupt potential outcome")
            ok = err == 0
            if (not np.isfinite(score[ok]).all()
                    or ((score[ok] < 0) | (score[ok] > 1)).any()):
                raise ValueError("corrupt successful forecast")
            failed_present = score[~ok][~np.isnan(score[~ok])]
            if (not np.isfinite(failed_present).all()
                    or ((failed_present < 0) | (failed_present > 1)).any()):
                raise ValueError("corrupt failed forecast")

        seen_requests.update(ids)
        seen_users.update(users)
        last_window = window_id
        used += 1
        active = ["canary" if route(user, active_share) == "canary" else "stable"
                  for user in users]
        records = []
        for index, version in enumerate(active):
            records.append({"version": version,
                            "error": int(potential.iloc[index][f"{version}_error"]),
                            "latency_ms": float(potential.iloc[index][f"{version}_latency_ms"]),
                            "score": potential.iloc[index][f"{version}_score"]})
            if active_share == 1.0:
                records.append({"version": "stable",
                                "error": int(potential.iloc[index].stable_error),
                                "latency_ms": float(potential.iloc[index].stable_latency_ms),
                                "score": potential.iloc[index].stable_score})
        healths = health(pd.DataFrame.from_records(records))
        verdict = decide(healths["stable"], healths["canary"], plan.rules)
        if verdict["decision"] == "rollback":
            journal.append(event(window_id, active_share, healths["stable"], healths["canary"],
                                 "rollback", verdict["reasons"], verdict["error_p"], verdict["error_alpha"]))
            return {"status": "rolled_back", "active_share": 0.0, "journal": journal}
        if verdict["decision"] == "wait":
            streak = 0
            journal.append(event(window_id, active_share, healths["stable"], healths["canary"],
                                 "wait", verdict["reasons"], verdict["error_p"], verdict["error_alpha"]))
        else:
            streak += 1
            if streak < plan.hold_windows:
                journal.append(event(window_id, active_share, healths["stable"], healths["canary"],
                                     "wait", ["hold_duration"], verdict["error_p"], verdict["error_alpha"]))
            else:
                journal.append(event(window_id, active_share, healths["stable"], healths["canary"],
                                     "continue", verdict["reasons"], verdict["error_p"], verdict["error_alpha"]))
                if step == len(plan.shares) - 1:
                    return {"status": "promoted", "active_share": active_share, "journal": journal}
                step += 1
                active_share = plan.shares[step]
                used = 0
                streak = 0
        if used >= plan.max_windows_per_step:
            journal[-1]["reasons"] = ["hold_timeout"]
            return {"status": "paused", "active_share": active_share, "journal": journal}

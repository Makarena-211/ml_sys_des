"""In-memory deterministic windows; no CSV or run artifacts are required."""
import argparse
import numpy as np
import pandas as pd


def make_stream(scenario="healthy", seed=2026, windows=16, window_size=50_000):
    """Yield potential outcomes of two services for unique, independent users.

    No fraud labels: error means an HTTP/timeout failure, not model error.
    Window indices are logical time, not a production traffic-rate estimate.
    Scores are diagnostic synthetic values, not calibrated fraud probabilities.
    """
    if scenario not in {"healthy", "errors", "drift", "latency"}:
        raise ValueError("unknown scenario")
    if windows < 1 or window_size < 1:
        raise ValueError("positive stream size required")
    rng = np.random.default_rng(seed)
    for window in range(windows):
        ids = np.arange(window * window_size, (window + 1) * window_size)
        frame = pd.DataFrame({
            "window_id": window,
            "request_id": [f"order-{i}" for i in ids],
            "user_id": [f"u{i}" for i in ids],
        })
        # Draw in the same order in every scenario for controlled comparisons.
        for version in ("stable", "canary"):
            error_rate = 0.04 if scenario == "errors" and version == "canary" else 0.002
            error = rng.random(window_size) < error_rate
            latency = rng.lognormal(np.log(35), 0.18, window_size)
            if scenario == "latency" and version == "canary":
                latency += 60
            latency[error] = 100.0  # observed timeout duration
            score = rng.beta(1, 60, window_size)
            if scenario == "drift" and version == "canary":
                score = np.clip(score * (1 + 0.1 * window), 0, 1)
            score[error] = np.nan
            frame[f"{version}_error"] = error
            frame[f"{version}_latency_ms"] = latency
            frame[f"{version}_score"] = score
        yield frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    window = next(make_stream(seed=args.seed))
    print(f"seed={args.seed}, rows={len(window)}, columns={len(window.columns)}")

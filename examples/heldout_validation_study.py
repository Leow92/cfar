"""Held-out validation study: how well does a cfar calibration survive fresh data?

This is the validator-validating script for cfar 0.5.0. It answers, with
numbers instead of claims:

1. ORACLE CONTROL — when the threshold is the TRUE analytic quantile, the
   false ``over_budget`` rate should approximate the nominal 2.5%
   (Clopper-Pearson lower limit above target). If it does not, the verdict
   machinery is broken, not the data.

2. SPLIT-PROTECTION CONTROLS — validating on the calibration data must be
   REFUSED (exact-case overlap), and a scorer with the wrong identity must
   be REFUSED.

3. THE SWEEP — realized held-out PFA across score distributions, methods,
   and calibration sample sizes, R repetitions per cell, with Monte Carlo
   uncertainty on every rate. Every cell is printed, favorable or not:
   small n_cal swings the realized PFA far from the target, saturated
   scores break the EVT tail fit, and thin tails trigger the recorded
   fallback. Those cells are the point.

Run:  python examples/heldout_validation_study.py [--quick]
      --quick: R=25, reduced grid (~15 s) — smoke only, not citable.
Full run: ~2-3 minutes, deterministic (seeded), numpy + scipy only.
"""

from __future__ import annotations

import sys
import zlib

import numpy as np
from scipy import stats
from scipy.special import expit

sys.path.insert(0, "src")

from cfar import (  # noqa: E402
    CalibrationError,
    CalibrationManifest,
    MultiRouteCalibrator,
    ValidationError,
    calibrate_from_dataset,
    validate_from_dataset,
    validate_pfa,
)

TARGET_PFA = 0.05


# ---------------------------------------------------------------- distributions
def logit_normal(n: int, rng: np.random.Generator) -> np.ndarray:
    return expit(rng.normal(0.0, 1.0, size=n))


def beta_2_8(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.beta(2.0, 8.0, size=n)


def saturated(n: int, rng: np.random.Generator) -> np.ndarray:
    """LLM yes/no style: 90% spread mass + 10% point mass at the bound."""
    body = rng.uniform(0.0, 0.5, size=int(0.9 * n))
    spike = np.full(n - body.size, 1.0)
    out = np.concatenate([body, spike])
    rng.shuffle(out)
    return out


DISTRIBUTIONS = {
    "logit_normal": (logit_normal, float(expit(stats.norm.ppf(0.95)))),
    "beta_2_8": (beta_2_8, float(stats.beta.ppf(0.95, 2.0, 8.0))),
    "saturated": (saturated, None),  # no analytic oracle
}


# ---------------------------------------------------------------- helpers
def wilson_rate(k: int, n: int) -> str:
    """Rate with a Wilson 95% interval — the MC uncertainty of a rate."""
    if n == 0:
        return "n/a"
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return f"{p * 100:5.1f}% [{max(0, center - half) * 100:4.1f}, {min(1, center + half) * 100:4.1f}]"


def oracle_control(dist_name: str, R: int, n_heldout: int, seed: int) -> dict:
    """False-verdict rates when the threshold IS the true quantile."""
    sampler, oracle = DISTRIBUTIONS[dist_name]
    assert oracle is not None
    rng = np.random.default_rng(seed)
    counts = {"over_budget": 0, "conservative": 0, "inconclusive": 0}
    for _ in range(R):
        heldout = sampler(n_heldout, rng)
        report = validate_pfa(
            _oracle_manifest(oracle), { "r": heldout }
        )
        counts[report.routes["r"].verdict] += 1
    return counts


def _oracle_manifest(threshold: float) -> CalibrationManifest:
    """Single-route manifest whose threshold is the analytic quantile."""
    from cfar import RouteArtifact

    artifact = RouteArtifact(
        route="r", threshold=threshold, ci_low=threshold, ci_high=threshold,
        target_pfa=TARGET_PFA, reference_pfa=TARGET_PFA, method="evt_montecarlo",
        n_samples=0, n_simulations=0, ks_pvalue=1.0, h1_recall=None,
        h0_quantiles=[0.5], tail_params={}, h0_sample=None,
    )
    return CalibrationManifest(
        cfar_version="study", created_at="study", system_pfa_budget=None,
        routes={"r": artifact},
    )


def sweep_cell(dist_name: str, method: str, n_cal: int, R: int,
               n_heldouts: list[int], seed: int) -> dict:
    """One grid cell: realized PFA distribution + verdict rates + failures."""
    sampler, _ = DISTRIBUTIONS[dist_name]
    rng = np.random.default_rng(seed)
    realized: list[float] = []
    verdicts = {n: {"over_budget": 0, "conservative": 0, "inconclusive": 0}
                for n in n_heldouts}
    failures = {"calibration_error": 0, "tail_fallback": 0, "ks_advisory": 0}
    for rep in range(R):
        cal_scores = sampler(n_cal, rng)
        try:
            result = MultiRouteCalibrator(
                target_pfa=TARGET_PFA, method=method, random_state=rep,
            ).calibrate({"r": cal_scores})
        except (ValidationError, CalibrationError):
            failures["calibration_error"] += 1
            continue
        artifact = result.manifest.routes["r"]
        if artifact.tail_fallback_used:
            failures["tail_fallback"] += 1
        if artifact.ks_pvalue < 0.05:
            failures["ks_advisory"] += 1
        threshold = artifact.threshold
        for n_heldout in n_heldouts:
            heldout = sampler(n_heldout, rng)
            k = int(np.sum(heldout > threshold))
            lo, hi = _cp(k, n_heldout)
            if lo > TARGET_PFA:
                verdicts[n_heldout]["over_budget"] += 1
            elif hi < TARGET_PFA:
                verdicts[n_heldout]["conservative"] += 1
            else:
                verdicts[n_heldout]["inconclusive"] += 1
            if n_heldout == n_heldouts[0]:
                realized.append(k / n_heldout)
    return {
        "realized": np.asarray(realized),
        "verdicts": verdicts,
        "failures": failures,
        "n_ok": len(realized),
    }


def _cp(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


# ---------------------------------------------------------------- controls
def exact_oracle_rates(n_heldout: int) -> dict:
    """EXACT false-verdict rates by binomial enumeration - no MC noise.

    With the threshold at the true quantile, K ~ Binomial(n, target); the
    verdict is a deterministic function of K, so summing the pmf over
    verdicts gives the exact rates.
    """
    ks = np.arange(n_heldout + 1)
    pmf = stats.binom.pmf(ks, n_heldout, TARGET_PFA)
    rates = {"over_budget": 0.0, "conservative": 0.0, "inconclusive": 0.0}
    for k, p in zip(ks, pmf):
        if p == 0.0:
            continue
        lo, hi = _cp(int(k), n_heldout)
        if lo > TARGET_PFA:
            rates["over_budget"] += p
        elif hi < TARGET_PFA:
            rates["conservative"] += p
        else:
            rates["inconclusive"] += p
    return rates


def run_oracle_controls(R: int) -> None:
    print("=" * 78)
    print("CONTROL 1 — ORACLE THRESHOLD (true quantile; false over_budget ~ 2.5%)")
    print("=" * 78)
    print("1a. EXACT binomial enumeration (deterministic, no Monte Carlo noise):")
    print(f"{'n_heldout':>10} {'over_budget':>12} {'conservative':>14} {'inconclusive':>14}")
    for n_heldout in (200, 1000, 5000):
        rates = exact_oracle_rates(n_heldout)
        print(f"{n_heldout:>10} {rates['over_budget'] * 100:>11.2f}% "
              f"{rates['conservative'] * 100:>13.2f}% "
              f"{rates['inconclusive'] * 100:>13.2f}%")
    print()
    print(f"1b. Monte Carlo cross-check (R={R}, Wilson 95% CIs):")
    print(f"{'distribution':<14} {'n_heldout':>9} {'over_budget':<24} "
          f"{'conservative':<24} {'inconclusive':<24}")
    for dist_name in ("logit_normal", "beta_2_8"):
        for n_heldout in (200, 1000, 5000):
            counts = oracle_control(dist_name, R, n_heldout, seed=1000 + n_heldout)
            print(f"{dist_name:<14} {n_heldout:>9} "
                  f"{wilson_rate(counts['over_budget'], R):<24} "
                  f"{wilson_rate(counts['conservative'], R):<24} "
                  f"{wilson_rate(counts['inconclusive'], R):<24}")
    print("Nominal: over_budget ~2.5%, conservative ~2.5%, inconclusive ~95% "
          "(exact 95% Clopper-Pearson limits); the enumeration is the "
          "reference, the MC run is a sanity check on the plumbing.\n")


def run_split_controls() -> None:
    print("=" * 78)
    print("CONTROL 2 — SPLIT PROTECTION (must REFUSE)")
    print("=" * 78)
    records = (
        [{"case": f"benign case {i}", "label": "benign"} for i in range(300)]
        + [{"case": f"signal case {i}", "label": "sig"} for i in range(150)]
    )

    def scorer(texts):
        rng = np.random.default_rng(7)
        loc = 3.0 if "signal" in texts[0] else 0.0
        return expit(rng.normal(loc, 1.0, size=len(texts)))

    evidence = calibrate_from_dataset(
        scorer, records, route="r", signal_label="sig", target_pfa=TARGET_PFA,
    )
    try:
        validate_from_dataset(
            evidence.manifest, scorer, records, route="r", signal_label="sig",
        )
        print("FAIL: same-split validation was accepted")
    except ValidationError as exc:
        print(f"PASS: same-split refused — {str(exc)[:70]}...")
    try:
        validate_from_dataset(
            evidence.manifest, scorer,
            [r for r in records if r["label"] == "benign"][:20]
            + [{"case": f"benign case {i}", "label": "benign"} for i in range(100)],
            route="r", signal_label="sig",
        )
        print("FAIL: partial-overlap validation was accepted")
    except ValidationError as exc:
        print(f"PASS: partial overlap refused — {str(exc)[:70]}...")
    print()

    print("=" * 78)
    print("CONTROL 3 — IDENTITY BINDING (wrong scorer must REFUSE)")
    print("=" * 78)
    ev2 = calibrate_from_dataset(
        scorer, records, route="r", signal_label="sig", target_pfa=TARGET_PFA,
        scorer_identity={"model": "m1"},
    )
    heldout = (
        [{"case": f"fresh benign {i}", "label": "benign"} for i in range(200)]
        + [{"case": f"fresh signal {i}", "label": "sig"} for i in range(100)]
    )
    try:
        validate_from_dataset(
            ev2.manifest, scorer, heldout, route="r", signal_label="sig",
            scorer_identity={"model": "not-m1"},
        )
        print("FAIL: mismatched identity was accepted")
    except ValidationError as exc:
        print(f"PASS: wrong identity refused — {str(exc)[:70]}...")
    report = validate_from_dataset(
        ev2.manifest, scorer, heldout, route="r", signal_label="sig",
        scorer_identity={"model": "m1"},
    )
    print(f"PASS: matching identity verified (identity_checked={report.identity_checked})\n")


# ---------------------------------------------------------------- sweep
def run_sweep(R: int, n_cals: list[int], n_heldouts: list[int]) -> None:
    print("=" * 78)
    print(f"SWEEP — realized held-out PFA at target {TARGET_PFA}  "
          f"(R={R} reps/cell, verdict rates at n_heldout={n_heldouts})")
    print("=" * 78)
    header = (f"{'dist':<13} {'method':<16} {'n_cal':>5} | {'PFA med':>8} "
              f"{'q05':>6} {'q95':>6} | {'over@' + str(n_heldouts[0]):<24} "
              f"{'over@' + str(n_heldouts[1]):<24} | {'fallback':<10} {'ks<.05':<8} {'err':<6}")
    print(header)
    print("-" * len(header))
    for dist_name in DISTRIBUTIONS:
        for method in ("empirical", "beta_montecarlo", "evt_montecarlo"):
            for n_cal in n_cals:
                cell = sweep_cell(
                    dist_name, method, n_cal, R, n_heldouts,
                    seed=zlib.crc32(
                        f"{dist_name}:{method}:{n_cal}".encode()
                    ) % (2**31),
                )
                if cell["n_ok"] == 0:
                    print(f"{dist_name:<13} {method:<16} {n_cal:>5} | "
                          f"{'ALL CALIBRATIONS FAILED':>34}")
                    continue
                r = cell["realized"]
                v = cell["verdicts"]
                print(f"{dist_name:<13} {method:<16} {n_cal:>5} | "
                      f"{np.median(r):>8.4f} {np.quantile(r, 0.05):>6.3f} "
                      f"{np.quantile(r, 0.95):>6.3f} | "
                      f"{wilson_rate(v[n_heldouts[0]]['over_budget'], R):<24} "
                      f"{wilson_rate(v[n_heldouts[1]]['over_budget'], R):<24} | "
                      f"{cell['failures']['tail_fallback'] / R:<10.2f} "
                      f"{cell['failures']['ks_advisory'] / R:<8.2f} "
                      f"{cell['failures']['calibration_error'] / R:<6.2f}")
    print()
    print("Reading: 'PFA med/q05/q95' is the distribution of the realized held-out")
    print("PFA across reps (computed at n_heldout=%d); 'over@n' is the share of reps" % n_heldouts[0])
    print("whose Clopper-Pearson lower limit exceeded the target at that held-out")
    print("size, with a Wilson 95% interval as the Monte Carlo uncertainty.")
    print("Every cell is printed — the ugly ones (small n_cal, saturated scores)")
    print("are the honest content of this study.")


def main() -> None:
    quick = "--quick" in sys.argv
    R = 25 if quick else 100
    n_cals = [30, 300] if quick else [30, 100, 300, 1000]
    n_heldouts = [200, 1000]
    print(f"cfar held-out validation study  (R={R}, quick={quick})\n")
    run_oracle_controls(R)
    run_split_controls()
    run_sweep(R, n_cals, n_heldouts)


if __name__ == "__main__":
    main()

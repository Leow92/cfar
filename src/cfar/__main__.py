"""`python -m cfar` — terminal usage map for humans and AI agents."""

import sys

from cfar import __version__

USAGE = f"""cfar {__version__} — Constant False Alarm Rate calibration and gating
for AI systems (numpy + scipy only, model-agnostic, operates on [0, 1] scores).

Three ways in — the only hard requirements are an H0 (benign) sample of at
least 30 scores per route and a false-alarm budget; H1 samples, prompts,
and dataset files are optional layers:

1. Raw scores (no texts, no model, no dataset):
     from cfar import MultiRouteCalibrator, RuntimeGate
     evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(h0_scores)
     gate = RuntimeGate.from_manifest(evidence.save_manifest("m.json"))

2. Texts + ScoreFn (your model composed with an adapter):
     from cfar import calibrate_from_texts
     evidence = calibrate_from_texts(scorers, h0_texts, h1_texts=None,
                                     target_pfa=0.05)

3. Labeled dataset ({{"case", "label"}} JSON; cfar partitions H0/H1):
     from cfar import calibrate_from_dataset
     evidence = calibrate_from_dataset(score_fn, "data.json",
                                       route="r", signal_label="s")

Compare candidates under the same budget (paired_recall() is the
decisive test between the top two):
     compare_scorers(...) / compare_scorers_on_dataset(...)
Plan the held-out sample size before collecting it:
     plan_pfa(0.05)  # convention labeled: two-sided matches the verdicts
     plan_power(0.05, 450)  # whole verdict distribution at candidate true PFAs
Validate on held-out data (refuses overlap with the calibration split):
     validate_pfa(manifest, heldout_h0) / validate_from_texts(...)
     / validate_from_dataset(...)
Validate the joint any-route rate (system level, cluster-aware):
     validate_system_pfa(...) / validate_system_from_texts(...)
Measure a fixed rule you did not calibrate (blocklist, LLM verdict router):
     validate_fixed_rule(predictions, gold, target_pfa=0.05)
     paired_fixed_rules(a, b, gold)  # McNemar within benign and signal
Diff two manifests — deterministic facts only, no statistical claims:
     compare_manifests(old, new, reference_scores=...)
Export a self-contained HTML validation report (not a certificate):
     report.export_report("validation.html")
Decide multi-route cases with explicit states (abstain, never guess):
     gate.decide(scores) / summarize_decisions(decisions)
     decision.to_dict()  # the decision half of a JSONL log record
Compare any score against its threshold — the one strict operator:
     exceeds(score, threshold)  # score > gamma; equality is not exceedance
     gate.exceeds(route, score)  # validates route + score first
Monitor live benign traffic against the calibrated fingerprint:
     DriftMonitor.from_manifest("m.json").check(route, live_scores)

Full guide: README.md in the package source.
"""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if any(arg in ("--version", "-V") for arg in argv):
        print(__version__)
        return 0
    print(USAGE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

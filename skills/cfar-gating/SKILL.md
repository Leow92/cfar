---
name: cfar-gating
description: Calibrate, validate, and decide tool-routing and dispatch in AI agents with cfar (pip install cfar) - statistical thresholds for "which tool fires", false-dispatch budgets, sample-size + power planning, held-out + system-level validation, fixed-rule measurement, strict-operator gating, manifest diffing, explicit multi-route decision states, drift monitoring. Use when building or fixing agent orchestrators, semantic routers, tool dispatch, RAG-vs-tool decisions, or any right-tool/right-decision gating. Repo lives at github.com/Leow92/cfar.
user-invocable: true
allowed-tools: bash read_file grep write_file
---

# cfar — right-tool / right-decision gating for AI agents

## The problem

Agent orchestrators gate tool dispatch on hand-tuned cutoffs
(`if similarity > 0.7: call_search()`). That number has no statistical
meaning: the false-dispatch rate is unknown, no alarm budget exists, and
silent degradation goes undetected. cfar replaces it with calibrated
thresholds: `P(dispatch | benign query) <= target_pfa`, per tool, under a
system-wide budget.

## When to use this skill

- An agent decides **which tool / sub-agent / branch to invoke** (tool
  routing, semantic dispatch, RAG-vs-direct-answer, escalation).
- A decision of the form **"should this fire at all"** (guardrails are this
  same pattern with higher stakes).
- Multi-tool queries: one query legitimately needs several tools.
- Someone proposes a hand-tuned threshold, a verbalized LLM self-rating,
  or "just use top-1 routing".

## The workflow

1. **Routes = decisions.** One cfar route per tool (or per decision). The
   route's threshold answers: "does this query justify firing this tool?"
2. **Plan before you collect.** `plan_pfa(0.05)` says how much held-out
   data certification needs: 72 cases at zero exceedances under the
   two-sided convention cfar verdicts use (one-sided numbers are smaller
   and NOT the verdict convention — the plan labels this). `plan_power(0.05,
   450)` says what you will DETECT: the whole verdict distribution at each
   candidate true PFA — a true-8% rule at a 5% target is caught 72% of the
   time at n=450 (read the false-conservative column first: it is the
   safety-critical error). Then collect
   H0 = queries that should NOT fire the tool, with near-miss negatives
   (queries that look similar but belong to another tool) — too-easy
   negatives inflate calibration and it fails on real traffic. H1 =
   queries that should fire it (optional, powers recall + comparison).
3. **Compare scorers** (`compare_scorers` / `compare_scorers_on_dataset`)
   before committing: embedding cosine, probability heads, keyword
   heuristics — ranked by recall at the same budget, with advisories.
   `comparison.paired_recall()` is the decisive test between the top two:
   exact McNemar on the discordant cases, cluster-aware.
4. **Calibrate** with `calibrate_from_texts` / `calibrate_from_dataset` /
   raw scores. Multi-tool: `system_pfa=0.05` splits the budget across
   tools (Sidak). Record the prompt + `scorer_identity` (model, channel),
   `score_semantics=` (what the scores are — thresholds do not transfer
   across semantics), and `decision_scope=` (what decision they feed,
   e.g. `first_action_original_query`).
5. **Validate on a held-out split** — per route (`validate_from_texts` /
   `validate_from_dataset`) AND system-level
   (`validate_system_from_texts`: does ANY route fire on a benign
   query?). cfar refuses overlap with the calibration data. Verdicts are
   exact Clopper-Pearson: `over_budget` / `conservative` /
   `inconclusive`. `inconclusive` is not "validated".
   `report.export_report("validation.html")` writes a self-contained HTML
   report with CONTAMINATED / IDENTITY UNVERIFIED / INCONCLUSIVE bannered.
   Sibling/paraphrase queries correlate — declare the unit with
   `cluster_ids=` or the exact limits do not apply.
6. **Decide + monitor.** `gate.decide(scores)` returns an explicit state
   (`correct_accept` / `wrong_accept` / `abstain_zero` /
   `abstain_multiple` / `uncalibrated_route` / `invalid_identity`);
   under the default policy multiple activations abstain — never
   false-execute. `summarize_decisions()` gives joint metrics (coverage,
   accepted precision, conflict rate). `decision.to_dict()` is the
   decision half of a JSONL log record — add schema/cfar versions, the
   manifest SHA, a pseudonymous case id, and the identity result.
   `DriftMonitor.check()` on labeled benign traffic; drift means
   recalibrate.
7. **Measure fixed rules; diff recalibrations.** A rule you did not
   calibrate (keyword filter, blocklist, LLM JSON-verdict router) is
   measured, never certified: `validate_fixed_rule(predictions, gold,
   target_pfa=)` — realized false-alarm + catch rates with exact limits;
   abstentions and empty denominators refuse. `paired_fixed_rules(a, b,
   gold)` runs McNemar separately within benign and signal units. After
   recalibrating, `compare_manifests(old, new)` is a deterministic diff
   (threshold deltas, changed fields, decision flips on reference
   scores) — facts only; operational impact needs fresh paired
   validation.

## Hard rules

- **Never hand-tune a dispatch threshold.** Calibrate it from benign
  traffic under an explicit budget.
- **Compare with the strict operator.** cfar calibrates `P(score > γ | H0)`;
  use `gate.exceeds(route, score)` — never `>=`. A score equal to the
  threshold is not an exceedance.
- **The fail policy is part of the design.** Optimization gates may
  fail-open (logged, with a reason in the decision log); guardrails
  fail-closed; an identity mismatch fails fast — a threshold married to
  a different scorer is a silent miscalibration.
- **Never use verbalized LLM self-ratings** ("on a scale of 0-10...") as a
  score channel — they polarize and are uncalibratable. Use the model's
  native probability channel (logits, logprobs, cosine similarity).
- **Never hand-roll multi-route dispatch.** Use `gate.decide()`;
  abstention is a valid outcome, and `uncalibrated_route` /
  `invalid_identity` mean the decision is uncertifiable — count them,
  do not route around them.
- **Never validate on the calibration split.** cfar refuses it; do not
  bypass with `allow_overlap=True` except for teaching demos.
- **Declare the independent unit.** Sibling queries (paraphrases, template
  families) violate the independence the exact limits assume — pass
  `cluster_ids=` to validation and paired tests.
- **n_cal >= 300 per route** (minimum 30). Below that the realized PFA
  swings far from target — the validation study quantifies it.
- **Read the advisories.** Thin tails, KS misfit, low recall — they are
  the audit working.
- **A weak scorer is reported, not repaired.** The fix is a better prompt
  or model; `compare_scorers` + `paired_recall()` tell you which.

## Reference (source of truth — do not copy API details here)

- `python -m cfar --help` — usage map for the installed version
- README.md in this repo — three entry levels, planning + power,
  validation, system-level validation, fixed rules, manifest diffing,
  multi-route decisions, CI regression policy, decision logging, budgets
- `examples/bank_orchestrator.py` — multi-tool routing end to end
- `examples/heldout_validation_study.py` — what validation can and cannot
  establish, with numbers
- STATUS.md — honest limitations and backlog

## Minimal skeleton

`template.py` next to this file: routes -> plan -> H0/H1 datasets ->
compare (+ paired test) -> calibrate (system_pfa, score contract) ->
validate held-out (per-route + system) -> decide + drift. Adapt the
scorer to the model's native channel.

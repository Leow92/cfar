# cfar — Constant False Alarm Rate gating for AI systems

`cfar` calibrates and operates decision thresholds for AI systems — agent
orchestrators, semantic routers, guardrails, binary classifiers. You give
it the score distribution of your benign traffic and a false-alarm budget;
it gives you the cutoff, the audit trail, the runtime gate, and the drift
alarm.

- Runtime dependencies: `numpy` + `scipy`. Nothing else.
- Model-agnostic: cfar never loads models, and it never inspects or
  persists your input texts — it operates on bounded `[0, 1]` confidence
  scores. Prompts you explicitly pass for the audit trail are the one
  recorded exception (as a SHA-256 hash in reports).
- Deterministic calibration (seeded), JSON manifests, self-contained
  HTML/SVG audit reports.

## Installation

```bash
pip install cfar        # from PyPI
pip install -e .        # from a source checkout
```

Requires Python >= 3.10, `numpy >= 1.24`, `scipy >= 1.10`.
`python -m cfar --help` prints the usage map from any terminal.

## Three ways in

Everything reduces to one question: *given the benign (H0) score
distribution and a false-alarm budget, where must the cutoff sit?* Pick
the entry level that matches what you already have:

| level | entry point | you bring | cfar does |
|---|---|---|---|
| **1. raw scores** | `MultiRouteCalibrator(system_pfa=0.05).calibrate(h0)` | score arrays, e.g. `{"route": [...]}` | γ, CI, PFA, manifest |
| **2. texts + scorer** | `calibrate_from_texts(scorers, h0_texts, ...)` | texts + a `ScoreFn` | runs your scorer over the texts, then level 1 |
| **3. labeled dataset** | `calibrate_from_dataset(scorer, "data.json", route=..., signal_label=...)` | a `{"case", "label"}` JSON file + `ScoreFn` | validates the schema, partitions H0/H1 by label, then level 2 |

The only hard requirements at every level: **an H0 sample of at least 30
scores per route, and a budget** (`target_pfa` per route, or `system_pfa`
split across routes). Everything else is an optional layer:

- **H1 (signal) samples are optional** — γ is derived from H0 alone. H1
  only measures recall, and powers the comparison ranking.
- **Prompts are optional audit trail** — pass `prompt=` / `prompts=` and
  cfar records them in the manifest per route; the threshold is only
  valid for the prompt that produced it.
- **Comparisons work at any level** — `compare_scorers` (texts) and
  `compare_scorers_on_dataset` (dataset) calibrate every candidate under
  the same budget and rank them by H1 recall with Wilson 95% CIs.
- **Runtime is always the same two objects** — `RuntimeGate.evaluate()`
  over the manifest's thresholds, `DriftMonitor.check()` over its stored
  H0 baseline.

Naming rule: `calibrate_*` / `compare_*` are the two verbs; the bare form
takes the family's primitive input (score arrays for `calibrate`, shared
texts for `compare` — fair ranking requires cfar to run every candidate
over the same data), and `_from_texts` / `_on_dataset` mark the
convenience layers that hand cfar rawer material.

`examples/bank_three_levels.py` runs the same bank-assistant task at all
three levels and verifies they converge to identical gammas.

## Quickstart — the two-call floor

Raw scores; no texts, no model, no dataset, no prompt.

```python
import numpy as np
from scipy.special import expit
from cfar import MultiRouteCalibrator, RuntimeGate, DriftMonitor

rng = np.random.default_rng(0)

# 1. Collect bounded [0, 1] confidence scores per route (H0 = benign traffic).
h0 = {
    "router": expit(rng.normal(0.0, 1.0, size=5000)),    # e.g. via from_logits(...)
    "guard":  expit(rng.normal(-0.3, 1.0, size=5000)),   # e.g. via from_cosine(...)
}
h1 = {"router": expit(rng.normal(3.5, 1.0, size=2000))}  # optional signal sample

# 2. Calibrate cutoffs under a 5% system-wide false-alarm budget (Šidák FWER).
evidence = MultiRouteCalibrator(system_pfa=0.05).calibrate(h0, h1_scores=h1)
print(evidence.summary())
evidence.save_manifest("manifest.json")
evidence.export_report("audit_report.html")   # self-contained HTML + inline SVG

# 3. Gate at runtime — no magic numbers.
gate = RuntimeGate.from_manifest("manifest.json")
triggered = gate.evaluate({"router": 0.91, "guard": 0.12}, min_margin=0.05)

# 4. Monitor the benign score distribution for drift.
live_h0 = expit(rng.normal(0.0, 1.0, size=500))
report = DriftMonitor.from_manifest("manifest.json").check("router", live_h0)
print(report.drift_detected, report.ks_pvalue)
```

## Texts in: the scoring harness

Have texts rather than scores? Bring a `ScoreFn` — a callable mapping a batch
of texts to bounded `[0, 1]` scores, your model composed with an adapter — and
let cfar run the loop. The same `ScoreFn` runs offline and at runtime, so the
cutoff is derived from the scoring path that will gate in production.

The examples below use one concrete task — spotting bill emails — but the
pattern is identical for any binary decision: route a query or answer
inline, trip a guardrail, escalate a ticket, flag spam.

```python
score_fn = lambda emails: from_cosine(model.encode(emails) @ desc_emb)

# one call: score the datasets, calibrate, audit
evidence = calibrate_from_texts(
    {"bills": score_fn},
    h0_texts={"bills": benign_emails},
    h1_texts={"bills": bill_emails},
    target_pfa=0.05,
)

# or: evaluate several candidate scorers on the same data — every candidate
# is calibrated under the same budget, so the ranking is driven by H1
# recall (then fewest advisories); the table reports macro recall (each
# route counts equally) and micro recall (pooled) with a Wilson 95% CI on
# the micro estimate — non-overlapping CIs suggest a difference, overlapping
# ones are inconclusive (candidates share the same H1 texts, so use a
# paired test for inference)
comparison = compare_scorers(
    {"embedding": score_fn, "keywords": keyword_fn},
    h0_texts={"bills": benign_emails},
    h1_texts={"bills": bill_emails},
    target_pfa=0.05,
)
print(comparison.summary())
best = comparison.best   # .name, .evidence, .mean_h1_recall, .micro_recall, .n_advisories
```

The task description ("prompt") shapes the score distribution, so the
threshold is only valid for the prompt that produced it. Pass it explicitly
and cfar records it in the manifest per route — change the prompt and the
manifest is visibly stale. Both comparison entry points take the audit
trail: a string is recorded on every route the candidate calibrates, a
mapping gives per-route prompts for multi-route candidates:

```python
comparison = compare_scorers(
    {"detailed prompt": fn_a, "vague prompt": fn_b},
    h0_texts={"bills": benign_emails},
    h1_texts={"bills": bill_emails},
    prompts={"detailed prompt": desc_a, "vague prompt": desc_b},
    target_pfa=0.05,
)
comparison = compare_scorers_on_dataset(
    {"detailed prompt": fn_a, "vague prompt": fn_b},
    "emails.json", route="bills", signal_label="bill",
    prompts={"detailed prompt": desc_a, "vague prompt": desc_b},
    target_pfa=0.05,
)
evidence = calibrate_from_dataset(
    score_fn, "emails.json", route="bills", signal_label="bill",
    prompt=desc, target_pfa=0.05,
)
# evidence.manifest.routes["bills"].prompt == desc
```

A bare `ScoreFn` is accepted as a shortcut when there is exactly one route.
See `examples/email_bills.py` for a runnable end-to-end demo — labeled JSON
dataset → scorer comparison → calibration → runtime gate → drift check —
with no ML dependencies.

## Datasets in

Datasets are a single JSON array of labeled records with exactly two fields:

```json
{"case": "Your invoice #48122 for $129.90 is due on March 15", "label": "bill"}
```

| field | meaning |
|---|---|
| `case` | the raw input exactly as the scorer sees it at runtime — an email here, a query for a router |
| `label` | ground truth for the route: the signal class (`"bill"`) or benign H0 traffic (`"benign"`); drives the H0/H1 partition |

Workflow roles — calibration data, held-out evaluation traffic, live
monitoring samples — are separate dataset files, not extra fields.

cfar receives this schema directly: `load_dataset(path)` /
`validate_dataset(records)` validate it (raising `ValidationError` with the
offending record index), and `calibrate_from_dataset()` /
`compare_scorers_on_dataset()` consume it — records matching `signal_label`
become the H1 sample, all others the H0 sample.

The email demo ships four such files (`examples/data/emails_bills*.json`:
calibration / heldout / live / drift), generated deterministically by
`examples/make_email_dataset.py` on first run and cached under the
gitignored `examples/data/`, like all demo data.

## API map

| deliverable | API |
|---|---|
| Per-route cutoff γ with a 95% bootstrap CI, reference PFA, and a goodness-of-fit check | `MultiRouteCalibrator`, `calibrate_from_texts`, `calibrate_from_dataset` |
| A system-wide false-alarm budget split across routes (Šidák FWER) | `system_pfa=0.05` |
| Scorer / prompt comparison on the same data at the same budget, ranked by H1 recall (macro and pooled micro, Wilson 95% CI on micro) | `compare_scorers`, `compare_scorers_on_dataset` |
| Scorer validation: degenerate channels (constant or fully tied benign scores) fail loudly, and a candidate that cannot be calibrated is reported with its reason instead of aborting the comparison | `CalibrationError`, `ScorerComparison.failures` |
| A JSON manifest + self-contained HTML audit report (threshold, CI, prompt hash, tail-extrapolation flag) | `evidence.save_manifest()`, `evidence.export_report()` |
| Deployment verification: the scorer identity you are about to ship diffed against what was calibrated | `calibrate(..., scorer_identity=)`, `manifest.verify_identity(expected)` |
| A microsecond runtime gate over the calibrated thresholds, with a structured report and a strict fail-open guard | `RuntimeGate.evaluate()`, `RuntimeGate.evaluate_detailed()`, `evaluate(..., strict=True)` |
| Drift detection of live benign traffic against the stored H0 baseline | `DriftMonitor.check()` |

## How it works

Five steps, each a small API:

1. **Bring a scorer** — your model + task description wrapped in a
   `ScoreFn`, e.g. `lambda texts: from_cosine(model.encode(texts) @ desc_emb)`
   (or skip this and pass raw scores directly).
2. **Compare candidates** *(optional)* — prompts, models, or heuristics on
   the same data under the same budget; the ranking tells you whether the
   prompt must change or only the threshold.
3. **Calibrate** — one call turns the benign/signal samples into γ, CI,
   PFA, advisories, and a manifest (with the prompt recorded).
4. **Gate** — `RuntimeGate.evaluate()` returns every triggered route,
   ranked; lookup is a pre-cached dict access.
5. **Monitor** — `DriftMonitor.check()` compares live benign traffic to
   the stored H0 baseline; flagged drift means recalibrate.

```
OFFLINE CALIBRATION
  texts + ScoreFn ──────────▶ harness: calibrate_from_texts · compare_scorers
      │   (optional: run your scorer over the datasets for you)
      ▼
  raw model signals (logits / cosine similarities / token logprobs)
      │   adapters: from_logits · from_cosine · from_logprobs
      ▼
  bounded [0, 1] confidence scores
      │   H0 = benign / near-miss sample per route (+ optional H1 = signal)
      ▼
  estimators:  empirical ─────────────────┐
               beta_montecarlo ───────────┤   γ, 95% bootstrap CI,
               evt_montecarlo (default) ──┘   reference PFA, KS goodness-of-fit
      ▼
  CalibrationManifest (JSON) ──▶ audit report: self-contained HTML + inline SVG

RUNTIME
  live scores ─────▶ RuntimeGate.evaluate() ──▶ triggered routes (score > γ, ranked, margin-filtered)
  live H0 sample ──▶ DriftMonitor.check() ────▶ DriftReport (two-sample KS + Wasserstein)
```

## Estimation methods

| method | model | best for |
|---|---|---|
| `empirical` | none (direct quantile) | any shape; no extrapolation beyond the sample |
| `beta_montecarlo` | `Beta(a, b)` on `[0, 1]` | smooth unimodal score distributions |
| `evt_montecarlo` (default) | Generalized Pareto tail in logit space | heavy or bounded tails; extrapolates without ever leaving `[0, 1]` |

All methods return γ with a 95% bootstrap CI, the reference PFA (the PFA
of γ on the distribution it was derived from — near the target by
construction, not independent validation), and a KS goodness-of-fit
p-value (1.0 for the non-parametric `empirical` method).

### EVT detail (default)

Scores are mapped to unconstrained logit space `z = logit(s)` so tail
extrapolation can never produce values outside `[0, 1]` when mapped back via
`expit`. Exceedances above `u = quantile(z, 1 - tail_fraction)` are fitted
with a Generalized Pareto Distribution (`scipy.stats.genpareto.fit(...,
floc=0)`); a hybrid Monte Carlo simulation — empirical body with
probability `1 - tail_fraction`, `u + GPD(ξ, σ)` tail with probability
`tail_fraction` — yields `γ = quantile(s_MC, 1 - target_pfa)`. Bootstrap
CIs refit the GPD with a closed-form probability-weighted-moments (PWM)
estimator inside the loop, so a full calibration finishes in well under
250 ms.

**Thin tails are honest, not decorated.** When fewer than 10 exceedances
are available, a GPD fit would be statistical decoration — the estimator
falls back *explicitly* to the empirical quantile (no extrapolation),
records `tail_extrapolated=False` and `n_tail_exceedances` in the
manifest, and the calibrator attaches a mandatory advisory. Collect more
calibration samples before trusting the extreme tail.

## System-wide PFA budget (Šidák)

With `M` routes and a joint budget `system_pfa = α`, each route receives

```
α_route = 1 − (1 − α)^(1/M)
```

so the probability that *any* route raises a false alarm stays ≤ α. The
Šidák split assumes false alarms are independent across routes; positively
correlated scorers (same query, similar embedders) make the budget
conservative — the true family-wise rate stays at or under budget — while
strong negative correlation is not covered.

## Multi-tool queries

A query can legitimately require several routes at once — "look up the
population of Tokyo, then multiply it by twelve" needs both the KB sub-agent
and the calculator. `RuntimeGate.evaluate()` handles this by design:

- **Union semantics** — it returns *every* route whose score exceeds its own
  γ, ranked best-first, not just the top match.
- **The budget already covers it** — Šidák prices the event "a benign query
  triggers *any* route" per query, not per firing, so traffic that
  legitimately calls several tools never breaks the system PFA budget
  (under the independence assumption above — correlated scorers make it
  conservative).
- **`min_margin` is the eagerness dial** — runner-ups more than `min_margin`
  below the leader are dropped. Genuinely blended queries score close on
  both heads and survive; a faint secondary echo is suppressed.

```python
triggered = gate.evaluate({"calculator": 0.64, "kb_agent": 0.61})
# ['calculator', 'kb_agent'] -> dispatch both; dependency order is yours
```

Dependency ordering (e.g. the KB result feeding the calculator) is
orchestrator-side: cfar decides *which* routes fire, your execution plan
decides how they run. See `examples/` for runnable end-to-end demos,
including `multi_tool_query.py`.

## Adapters

```python
from cfar import from_logits, from_cosine, from_logprobs

scores = from_logits(logits, temperature=1.0)   # expit(logits / T)
scores = from_cosine(cosine_sims)                # (s + 1) / 2, clipped to [0, 1]
scores = from_logprobs(logprobs_2d)              # exp(mean(logprob)) per sequence
```

## What cfar needs from a scorer

A `ScoreFn` must emit **graded** confidence: a benign (H0) sample with
enough distinct values near the cutoff that its (1 − α) quantile is pinned.
A `ScoreFn` is one composed choice — the model is a parameter inside it,
never a cfar argument:

```
ScoreFn = your model + a channel (probability head / logprobs / cosine) + the prompt
```

The threshold is married to that exact triple: γ calibrated for one model,
channel, or prompt is meaningless for any other. The manifest records the
prompt (raw in the manifest, SHA-256 in reports), whatever identity
entries you declare — `calibrate(..., scorer_identity={"router":
{"model": "d3-edge", "channel": "probability head"}})` — and the raw H0
sample: the marriage certificate. Before deploying,
`manifest.verify_identity(expected)` diffs what you are about to ship
against what was calibrated and returns every mismatch — by default only
the entries you list are checked, so pass `strict=True` to also flag
routes and keys you did not cover; `DriftMonitor` is the divorce detector
— swap the model or prompt without recalibrating and live scores stop
matching the baseline.

cfar is agnostic about where the scores come from, but the channels are
not equal:

| channel | graded? | notes |
|---|---|---|
| decision-model probability head | yes | ideal — trained for exactly this |
| classifier sigmoid / softmax | yes | ideal |
| embedding cosine similarity | yes | ideal |
| LLM token logprobs | yes | the model's native uncertainty |
| LLM verbalized self-rating | weak | overconfident and polarized (clusters at 0 / 1); usable only while the model is genuinely uncertain |

Rule of thumb: **extract the model's native probability channel; never ask
a model to state one.** A verbalized rating collapses a rich next-token
distribution into a round number.

This makes cfar a **quality validator** as much as a calibrator. A scorer
whose benign scores are constant has no operating point to choose, and cfar
refuses to invent one — the error names the route and the reason. In a
`compare_scorers` run, a candidate that cannot be calibrated is listed
under "Failed candidates" with its reason instead of aborting the
comparison: a degenerate scorer is a finding about that candidate, not
about your evaluation.

## Drift monitoring

`DriftMonitor.check(route, live_h0_scores)` compares a live benign sample
(n ≥ 20) against the raw H0 score sample stored in the manifest, using the
two-sample Kolmogorov–Smirnov test and the Wasserstein distance.
`drift_detected` is raised when the KS p-value falls below `alpha`
(default `0.01`).

Three honest caveats:

- **The live sample must be labeled H0 traffic** — benign queries verified
  by human review or downstream labels, not raw production traffic. Raw
  traffic contains true positives; flagging those as "drift" is a category
  error.
- **`alpha` is per check.** Monitoring many routes or checking on a
  schedule inflates the family-wise alarm rate; a sequential alarm budget
  is planned work.
- **Legacy manifests (pre-0.4) store only a 101-point percentile
  fingerprint**, not the raw sample. There the monitor reports distances
  but no p-value and no alarm (`ks_pvalue is None`, `drift_detected is
  None`, `baseline_kind == "fingerprint"`) — a fingerprint is a set of
  ordered quantiles, not an i.i.d. sample, so the KS null does not hold.
  Recalibrate to get a genuine two-sample baseline.

## Why not hand-tuned thresholds

Production stacks gate on magic numbers. `if score > 0.75` means nothing
statistically: the right cutoff varies per model, per prompt template, and
per score scale — and nobody knows the resulting false-alarm rate.

| hand-tuned threshold | cfar cutoff |
|---|---|
| no statistical meaning | `P(score > γ \| H0) ≈ target PFA` |
| per-model folklore | calibrated from your own benign traffic |
| no alarm budget | Šidák-corrected system-wide PFA budget |
| silent degradation | KS + Wasserstein drift monitoring |

## What cfar is not

- **Not a model library.** You compose your model + task description into
  a `ScoreFn` (or pass raw scores); cfar never loads models or inspects
  text.
- **Not a scorer fixer.** cfar enforces the false-alarm budget on the
  calibration distribution (validate it on held-out H0 data before
  trusting it) and *measures* how well a scorer separates signal from
  benign traffic (H1 recall + advisories). A weak scorer is reported, not
  repaired — the fix is a better prompt or model, and `compare_scorers`
  tells you which.
- **Not conformal prediction.** Conformal gives distribution-free coverage
  guarantees for prediction sets and uncertainty bounds; cfar solves the
  binary-gate question — an extreme-tail quantile of the benign
  distribution under an explicit alarm budget — and wraps it in runtime
  gating, manifests, and drift monitoring. Complementary, not competing.
- **Not magic.** Calibration needs a benign (H0) sample of at least 30
  scores per route, and an optional signal (H1) sample for the recall
  check. Saturated or fully tied score tails fail loudly
  (`CalibrationError`) instead of producing a silent garbage cutoff, and
  thin tails fall back explicitly to the empirical quantile with a
  mandatory advisory.

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

## License

Apache-2.0 — see [LICENSE](https://github.com/Leow92/cfar/blob/main/LICENSE).

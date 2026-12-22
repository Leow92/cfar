# cfar — Implementation Status

> Last updated: **2026-12-16** · Package version: **0.3.1** · Overall status: **complete, all tests green, validated on real models, published on PyPI**

Quick links: [Modules](#module-status) · [Feature checklist](#feature-checklist) · [Verification](#last-verification-run) · [Known limitations](#known-limitations--backlog) · [Changelog](#changelog) · [Maintaining this file](#maintaining-this-file)

---

## At a glance

| Item | Value |
|---|---|
| Version | 0.3.1 |
| Python | >= 3.10 (verified on 3.14.7) |
| Runtime dependencies | `numpy>=1.24.0`, `scipy>=1.10.0` — nothing else |
| Test suite | **125 / 125 passing** (`pytest -v`, 4.5 s) |
| Packaging | `pip install -e .` verified (src layout, PEP 561 `py.typed`) |
| Real-model validation | 2 open-source decision models on real data — see [Verification](#last-verification-run) |
| License | Apache-2.0 |
| Repo state | Initial commit created on `main` (package + tests + examples) |

---

## Module status

| Module | Status | Contents |
|---|---|---|
| `src/cfar/exceptions.py` | done | `CFARError`, `ValidationError`, `CalibrationError` |
| `src/cfar/adapters.py` | done | `from_logits`, `from_cosine`, `from_logprobs` — bounded `[0,1]` float64, NaN-rejecting |
| `src/cfar/harness.py` | done | `ScoreFn` contract, `calibrate_from_texts` (texts → scores → calibration in one call), `compare_scorers` + `ScorerComparison` (candidate ranking by H1 recall at fixed PFA budget; uncalibratable candidates recorded as `ScorerFailure` instead of aborting), `calibrate_from_dataset` / `compare_scorers_on_dataset` (labeled datasets in, H0/H1 partitioned by label, prompt recorded per route) |
| `src/cfar/dataset.py` | done | `DatasetRecord` (frozen dataclass), `validate_dataset`, `load_dataset` — dependency-free `{"case", "label"}` schema validation |
| `src/cfar/estimators.py` | done | `estimate_threshold` + `EstimationResult`; `empirical`, `beta_montecarlo`, `evt_montecarlo` (default); PWM GPD bootstrap CI |
| `src/cfar/manifest.py` | done | `RouteArtifact`, `CalibrationManifest` (JSON save/load), `RuntimeGate` |
| `src/cfar/calibrator.py` | done | `MultiRouteCalibrator` (Šidák FWER), `ThresholdCalibrator`, `CalibrationEvidence` (summary / manifest / HTML+SVG report) |
| `src/cfar/monitor.py` | done | `DriftMonitor`, `DriftReport` (two-sample KS + Wasserstein) |
| `src/cfar/__main__.py` | done | `python -m cfar --help` / `--version` — terminal usage map (three entry levels) for humans and AI agents |
| `src/cfar/__init__.py` | done | Public API re-exports, `__version__` |
| `tests/` (6 files) | done | 125 tests: adapters, estimators, calibrator/gate, monitor, harness, dataset |
| `examples/` (8 demos) | done | Real-model integration demos: LLM logit router (Qwen2.5-0.5B-Instruct) + embedding semantic router (all-MiniLM-L6-v2) on real data (Dolly-15k / GSM8K / SQuAD); `email_bills.py` — zero-dependency end-to-end walkthrough; bank orchestrator suite — `bank_orchestrator.py` (multi-tool routing, Jinja2 prompt, near-miss negatives, drift), `bank_orchestrator_models.py` (real-model comparison: d3-edge vs mistral-small-latest vs keyword), `bank_three_levels.py` (same task at all three entry levels, verifies identical gammas) |
| `pyproject.toml` | done | Metadata, deps, `pythonpath=["src"]` for pytest |
| `README.md` | done | Usage-first README: three entry levels (raw scores / texts + scorer / labeled dataset) with the naming rule, quickstart, harness/dataset/schema/estimator references, scorer-channel quality table, PRD material (why / non-goals) demoted to reference sections |
| `LICENSE` | done | Full Apache-2.0 text |

---

## Feature checklist

### Adapters
- [x] `from_logits` — `expit(logits / temperature)`, temperature > 0 validated
- [x] `from_cosine` — `(s + 1) / 2` with clipping
- [x] `from_logprobs` — `exp(mean(logprob))` per sequence (2-D) or `exp(x)` (1-D)
- [x] All outputs strictly bounded `[0.0, 1.0]`, float64; NaN inputs rejected

### Dataset schema (cfar-received)
- [x] `{"case", "label"}` records — both non-empty strings, exact keys, validated with the offending record index in the error
- [x] `DatasetRecord` frozen dataclass; `validate_dataset(records)`; `load_dataset(path)` (JSON array; unreadable file / invalid JSON / non-array → `ValidationError`)
- [x] `calibrate_from_dataset(scorer, records, route=..., signal_label=...)` — single-route; H1 = `label == signal_label`, H0 = everything else
- [x] `compare_scorers_on_dataset(candidates, records, ...)` — bare-`ScoreFn` candidates on the same label partition, ranked as `compare_scorers`
- [x] Workflow roles (calibration / heldout / live / drift) are separate dataset files, not schema fields
- [x] Zero new dependencies — stdlib dataclass + cfar's `ValidationError` (pydantic rejected to keep numpy + scipy only)

### Scoring harness
- [x] `ScoreFn` contract: callable mapping a batch of texts to bounded `[0, 1]` scores (user composes model + adapter; cfar never loads models or inspects text)
- [x] `calibrate_from_texts(scorers, h0_texts, h1_texts, ...)` — one call from raw texts to `CalibrationEvidence`; bare `ScoreFn` shortcut for single-route setups
- [x] `compare_scorers(candidates, h0_texts, h1_texts, ...)` — calibrates every candidate on the same data under the same budget; ranks by mean H1 recall, then fewest advisories; pooled Wilson 95% CI on recall in `ScorerRanking` and the summary table (overlapping CIs = not distinguishable at that H1 sample size)
- [x] `calibrate_from_dataset` / `compare_scorers_on_dataset` — labeled datasets accepted directly (path or records); schema validated and H0/H1 partitioned by label
- [x] Prompt audit trail: `RouteArtifact.prompt` (manifest field, backward-compatible JSON); `calibrate_from_dataset(prompt=...)`, `compare_scorers_on_dataset(prompts={candidate: prompt})`, `MultiRouteCalibrator.calibrate(prompts={route: prompt})` — the threshold is only valid for the prompt that produced it, so changing the prompt makes the manifest visibly stale
- [x] `ScorerComparison.best` / `.summary()` — winner access + fixed-width ASCII ranking table; each ranking carries the full `CalibrationEvidence`
- [x] Scorer output validation: 1-D, one score per text, failures wrapped in `ValidationError` with the candidate/route named
- [x] Same `ScoreFn` used offline and at runtime — the cutoff cannot drift from the scoring path that produced it

### Estimators
- [x] Input contract: 1-D, n >= 30, finite, in `[0,1]`, non-constant; `0 < target_pfa < 0.5`
- [x] `empirical` — direct quantile + vectorized bootstrap 95% CI
- [x] `beta_montecarlo` — Beta MLE fit (`floc=0, fscale=1`), KS GOF, MC quantile
- [x] `evt_montecarlo` (default) — logit-space tail, GPD fit (`floc=0`), hybrid MC (empirical body + GPD tail), 0.80-quantile fallback for thin tails
- [x] Degenerate-tail and constant-input guards (`CalibrationError` / `ValidationError`)
- [x] Saturated-score behavior pinned by tests (LLM yes/no point masses at the [0, 1] bounds): partial saturation calibrates with the KS advisory firing on the misspecified tail; a fully tied tail raises `CalibrationError`; `empirical` returns the boundary quantile
- [x] Fast bootstrap CI via closed-form PWM GPD estimator (`c = 2 - 1/tau`, scipy POT convention)
- [x] Deterministic by default (`random_state=42`); accepts seed, `Generator`, or `None`

### Manifest & runtime gate
- [x] `RouteArtifact` frozen dataclass (threshold, CI, PFAs, KS p-value, H1 recall, 101-point `h0_quantiles` fingerprint, tail params)
- [x] `CalibrationManifest.to_dict / save / load / from_dict` — JSON round-trip tested
- [x] `RuntimeGate` — pre-cached `{route: threshold}` dict; `evaluate()` returns triggered routes ranked by score, `min_margin` filtering, unknown routes ignored

### Calibration
- [x] `target_pfa` (scalar or per-route dict) XOR `system_pfa` — mutually exclusive, validated
- [x] Šidák FWER: `alpha_route = 1 - (1 - alpha_sys)^(1/M)`
- [x] `h1_recall = mean(h1 > gamma)`; advisories when recall < 0.90 or KS p < 0.05
- [x] `CalibrationEvidence.summary()` — fixed-width ASCII table
- [x] `export_report()` — self-contained HTML, inline SVG histograms (H0/H1 + dashed γ line), no external resources

### Monitoring
- [x] `DriftMonitor.check()` — n >= 20 live scores vs 101-point baseline fingerprint
- [x] Two-sample KS + Wasserstein distance; `drift_detected = ks_pvalue < alpha` (default 0.01)

---

## Last verification run

| Check | Result |
|---|---|
| `pytest -v` | **125 passed, 0 failed, 0 warnings** (4.51 s, Python 3.14.7 / numpy 2.5.4 / scipy 1.18.1) |
| `pip install -e .` | OK — metadata + src layout valid |
| EVT accuracy (logit-normal, PFA 0.05) | γ = 0.838 vs analytic 0.8382; simulated PFA = 0.050 |
| Empirical / beta accuracy (Beta(2,8), PFA 0.05) | threshold within tolerance of `beta.ppf(0.95)`; simulated PFA ≈ 0.05 |
| Calibration speed (EVT, n = 2000–5000) | ~120 ms per route (budget: < 250 ms) |
| `RuntimeGate.evaluate()` latency | < 0.1 ms per call (dict-cached lookup) |
| Drift detection (synthetic) | stationary → no drift (KS p = 0.93); shifted → drift flagged |
| `examples/email_bills.py` (2026-12-14) | End-to-end harness demo runs clean on the labeled JSON dataset: `compare_scorers` ranks embedding cosine (recall 1.00) over keyword overlap (0.635, 2 advisories) at 5% PFA; winner calibrated (γ = 0.562, CI [0.549, 0.563]); 6/6 heldout emails gated correctly vs labels; stationary live traffic clean (KS p = 1.00), shifted finance newsletters flagged (KS p = 8e-20). One honest KS tail advisory on the toy template data — the audit working as intended. |
| `examples/bank_orchestrator.py` (2026-12-16) | Multi-tool bank router (4 tools, Jinja2 prompt, near-miss negatives): calibrates under system_pfa=0.05, 10/10 held-out exact tool-set matches (incl. multi-tool and no-tool cases); drift detection flags lexically-shifted benign traffic (KS p = 9e-36) while clearing stationary traffic. |
| `examples/bank_orchestrator_models.py` (2026-12-16) | Real-model comparison on the bank dataset: d3-edge (Decision 3.0, 0.6B, native probability head) calibrates cleanly (mean recall 0.75, Wilson CI [0.67, 0.79]); mistral-small-latest via verbalized self-ratings is **uncalibratable** — constant H0 on 3/4 routes (cfar refuses, recorded as `ScorerFailure`); keyword stand-in wins on synthetic data (recall 0.86) but is circular by construction. Key finding: verbalized LLM self-ratings are a degenerate score channel; use native probability channels. |
| `examples/bank_three_levels.py` (2026-12-16) | Same bank task at all three entry levels: raw scores / texts + ScoreFn / labeled dataset produce **bit-identical gammas** on all 4 routes (level 3 receives the per-route Šidák share, matching `system_pfa`'s internal split); 10/10 held-out gating. |

### Real-model validation (`examples/`, 2026-11-12)

Orchestrator demo: 1 tool (calculator) + 1 sub-agent (KB endpoint); real data
(H0 = Dolly-15k instructions, H1 = GSM8K math / SQuAD factual questions);
labels by dataset provenance; `system_pfa = 0.05` (Šidák → 2.53% per route).

| Check | Result |
|---|---|
| Demo A — Qwen2.5-0.5B-Instruct yes/no log-odds router (`from_logits`) | Pipeline works end-to-end (1,700 real queries, MPS). PFA held exactly (sim = 0.0253 = target). **Router cannot separate routes** (H1 recall 0.008 / 0.000) — advisories fired correctly. Prompt-change drift detected (KS p = 1.3e-23); same-prompt control clean (p = 0.81). |
| Demo B — all-MiniLM-L6-v2 embedding semantic router (`from_cosine`) | **Calculator route production-viable**: H1 recall 0.736 @ 2.53% PFA; 3/3 math and 3/3 benign held-out queries routed correctly; 1,700 queries scored in 2.9 s. KB route weak (recall 0.064) — flagged by advisory. Cosmetic route-description reword correctly NOT flagged as drift (p = 0.074, distribution unmoved). |
| Interpretation | cfar held the false-alarm budget on every real model and quantified which routes each decision model can actually support — instead of silently misrouting behind a hand-tuned threshold. |

---

## Known limitations & backlog

- [x] Published on PyPI (`pip install cfar`)
- [x] Initial commit created (v0.1.0: package + tests + examples)
- [ ] `beta_montecarlo` bootstrap CI uses the empirical quantile bootstrap (no per-resample Beta refit) — documented trade-off for speed
- [ ] EVT bootstrap CI uses a semi-analytic mixture quantile (PWM refit) rather than a full MC per resample — documented trade-off for speed
- [ ] KS p-values with fitted parameters are approximate (standard GOF caveat)
- [ ] Example demos label routes by dataset provenance (heuristic ground truth, not per-query human annotation)
- [ ] KB-route decision model in the demos is weak (embedding similarity to a single description); needs a stronger router (few-shot LLM, better descriptions, or a trained head) — cfar's audit quantifies the gap rather than hiding it
- [ ] Possible future work: Python 3.10–3.13 CI matrix, ruff/mypy config, publish workflow

---

## Changelog

### 0.3.1 — 2026-12-16
- README: the License section's link is now absolute (`github.com/Leow92/cfar/blob/main/LICENSE`) — the relative link rendered broken on PyPI, where the README stands alone. Doc-fix release; no code changes.

### 0.3.0 — 2026-12-16
- Prompt audit-trail symmetry: `compare_scorers` (texts level) now accepts `prompts=` like every other entry point — a string is recorded on every route the candidate calibrates; a mapping of route to prompt supports multi-route candidates (e.g. per-tool routing prompts). Unknown candidates/routes and empty prompts are rejected with the same error style as the dataset variant. +6 tests (125 total).
- Comparison robustness (`harness.py`): a candidate that cannot be calibrated (constant scores, degenerate tail, ...) is recorded as a `ScorerFailure` in `ScorerComparison.failures` and listed in the summary table under "Failed candidates" instead of aborting the whole comparison. Structural errors (route mismatch, malformed datasets) still fail fast — the split is: programming errors raise, empirical findings are reported. +3 tests (119 total).
- `python -m cfar` (`__main__.py`): `--help` prints the usage map (three entry levels, comparison + drift entry points); `--version` prints the version. Terminal discoverability for humans and AI agents.
- README restructured usage-first: "Three ways in" (raw scores / texts + scorer / labeled dataset) with the naming rule and the only-hard-requirements statement; "What cfar needs from a scorer" (graded channels table, `ScoreFn = model + channel + prompt` identity, quality-validator positioning); PRD material (why / non-goals) demoted to reference sections.
- Bank orchestrator examples: `bank_orchestrator.py` (multi-tool routing with a real Jinja2 prompt, near-miss negatives, held-out multi-tool/no-tool cases, drift), `bank_orchestrator_models.py` (real-model comparison: d3-edge vs mistral-small-latest vs keyword stand-in — mistral's verbalized self-ratings are uncalibratable, the documented degenerate-channel case), `bank_three_levels.py` (all three entry levels on the same task, bit-identical gammas).
- `.gitignore`: tool caches (mypy/ruff), coverage variants, `.env*` (secrets), editor/OS noise.

### 0.2.0 — 2026-12-14
- Scoring harness (`src/cfar/harness.py`): `ScoreFn` contract, `calibrate_from_texts()` (texts + scorer → calibrated evidence in one call), `compare_scorers()` + `ScorerComparison` (rank candidate scorers by H1 recall at a fixed false-alarm budget). cfar still never loads models or inspects text — users compose their model with a cfar adapter into a `ScoreFn`, and the same callable runs offline and at runtime.
- Labeled dataset support (`src/cfar/dataset.py` + harness entry points): cfar now receives datasets directly in the minimal `{"case", "label"}` schema — `DatasetRecord` / `validate_dataset()` / `load_dataset()` validate it (dependency-free; pydantic deliberately rejected to keep numpy + scipy only), and `calibrate_from_dataset()` / `compare_scorers_on_dataset()` partition H0 (benign) / H1 (signal) by label. Workflow roles (calibration / heldout / live / drift) are separate dataset files; the email demo ships four (`examples/data/emails_bills*.json`).
- Prompt audit trail: the task description behind a scorer is an explicit, recorded input — `RouteArtifact.prompt` in the manifest (backward-compatible), `prompt=` on `calibrate_from_dataset()`, `prompts=` on `compare_scorers_on_dataset()` and `MultiRouteCalibrator.calibrate()`. The email demo now compares two prompts for the same embedder (detailed: recall 1.00; vague: 0.265) and records the winner's prompt in the manifest.
- Readiness hardening: saturated-score tests pin the EVT behavior on LLM-style point masses at the score bounds; `ScorerRanking` carries a pooled Wilson 95% CI on recall (shown in the comparison table, with an explicit "overlapping CIs are not distinguishable" note); the summary budget line no longer overclaims ("PFA targeted on the fitted H0 model — check advisories"); README documents the Šidák independence assumption and positions cfar against conformal prediction.
- New example `examples/email_bills.py`: zero-dependency end-to-end walkthrough (labeled JSON dataset → scorer comparison → calibration → runtime gate → drift check), driven by `examples/data/emails_bills.json` (1,106 records following the demo dataset schema `{"case", "label", "split"}` with calibration / heldout / live / drift splits; regenerable via `examples/make_email_dataset.py`; the JSON is cached under the gitignored `examples/data/`, following the repo's demo-data convention).
- 23 new tests (102 total).

### 0.1.0 — 2026-11-12
- Initial implementation: adapters, three estimators (empirical / beta MC / EVT MC), Šidák multi-route budgeting, JSON manifests, `RuntimeGate`, `DriftMonitor`, HTML+SVG audit reports.
- 59-test suite, all passing.
- Real-model validation demos added (`examples/`): cfar audited two real open-source decision models (Qwen2.5-0.5B-Instruct logit router; all-MiniLM-L6-v2 embedding router) on real data (Dolly-15k / GSM8K / SQuAD). False-alarm budgets held exactly in all runs; the advisory system correctly exposed decision models that cannot separate their routes, and drift detection correctly flagged a real prompt change while clearing an unchanged control.
- Notable fixes during development:
  - PWM GPD estimator sign convention corrected to scipy's POT parameterization (`c = 2 - 1/tau`).
  - Degenerate-input guards switched from `var() == 0` to exact `min == max` (float variance of constants is not exactly zero).

---

## Maintaining this file

When making changes, update:

1. **Last updated** date (top) and **At a glance** table.
2. **Module status** — flip entries or add new modules/rows.
3. **Feature checklist** — tick `[x]` items or add `[ ]` ones for planned work.
4. **Last verification run** — replace with fresh `pytest -v` numbers after any change.
5. **Known limitations & backlog** — move finished items out, add new ones.
6. **Changelog** — add a `### <version> — <date>` section per release (Keep-a-Changelog style).

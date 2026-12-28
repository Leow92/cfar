# cfar — Implementation Status

> Last updated: **2026-12-28** · Package version: **0.7.0** · Overall status: **calibration, held-out + system-level validation, explicit multi-route decisions, planning, paired comparison, the strict operator, fixed-rule validation, power planning, manifest diffing, and HTML validation reports implemented and tested (356 tests green) — see Verification**

Quick links: [Modules](#module-status) · [Feature checklist](#feature-checklist) · [Verification](#last-verification-run) · [Known limitations](#known-limitations--backlog) · [Changelog](#changelog) · [Maintaining this file](#maintaining-this-file)

---

## At a glance

| Item | Value |
|---|---|
| Version | 0.7.0 |
| Python | >= 3.10 (verified on 3.14.7) |
| Runtime dependencies | `numpy>=1.24.0`, `scipy>=1.10.0` — nothing else |
| Test suite | **356 / 356 passing** (`pytest -v`, ~12 s) |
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
| `src/cfar/predicate.py` | done | `exceeds(score, threshold)` — the one strict operator (`score > γ`); scalar and ndarray paths; every comparison in cfar goes through it (0.7.0) |
| `src/cfar/harness.py` | done | `ScoreFn` contract, `calibrate_from_texts` (texts → scores → calibration in one call), `compare_scorers` + `PairedRecallTest` + `paired_recall_test` (exact McNemar on discordant units, cluster-aware via `cluster_ids=`, paired bootstrap CI on the recall difference; `ScorerComparison.paired_recall()` convenience), `ScorerComparison` (candidate ranking by H1 recall at fixed PFA budget — macro and pooled micro recall, Wilson CI on micro; uncalibratable candidates recorded as `ScorerFailure` instead of aborting), `calibrate_from_dataset` / `compare_scorers_on_dataset` (labeled datasets in, H0/H1 partitioned by label, prompt + scorer identity recorded per route) |
| `src/cfar/dataset.py` | done | `DatasetRecord` (frozen dataclass), `validate_dataset`, `load_dataset` — dependency-free `{"case", "label"}` schema validation |
| `src/cfar/estimators.py` | done | `estimate_threshold` + `EstimationResult`; `empirical`, `beta_montecarlo`, `evt_montecarlo` (default); PWM GPD bootstrap CI; `reference_pfa` (renamed from `simulated_pfa`, alias kept); explicit empirical fallback for thin tails; the 0.80-quantile tail fallback is recorded (`requested_tail_fraction`, `actual_tail_fraction`, `tail_fallback_used`) and never silent; `tail_extrapolated` means the target quantile lies in the modeled tail (Beta: beyond the sample), `model_based` records model usage separately |
| `src/cfar/decision.py` | done | `RouteDecision` + `decide_route` (explicit multi-route decision states: `correct_accept` / `wrong_accept` / `accept` / `abstain_zero` / `abstain_multiple` / `uncalibrated_route` / `invalid_identity`; policies `exactly_one` default, `top_one` with tie-abstain), `DecisionReport` + `summarize_decisions` (coverage, accepted precision, wrong-acceptance, abstention, conflict, zero-activation rates; graded metrics withheld for ungraded batches); `RouteDecision.to_dict()` / `DecisionReport.to_dict()` (JSON-ready decision-log halves) |
| `src/cfar/manifest.py` | done | `RouteArtifact`, `CalibrationManifest` (JSON save/load; pre-0.4 `simulated_pfa` key accepted), `verify_identity(expected, strict=)` (partial by default; strict requires full route + key coverage), `GateReport` + `RuntimeGate.evaluate_detailed` / `evaluate(strict=True)` (fail-open guard; strict also rejects unknown routes); `RuntimeGate.decide()` (explicit decision taxonomy, configurable policy, `identity_verified=` flag); `score_semantics` per route + `decision_scope` on the manifest (score contract recorded, legacy manifests default `None`); `RuntimeGate.exceeds(route, score)` (validates route + score, strict `>`); `compare_manifests` + `RouteDiff` / `ManifestDiff` (deterministic artifact diff — threshold/CI deltas, route adds/removes, changed fields, `comparable=False` reasons, decision flips on `reference_scores=`; no statistical claims) |
| `src/cfar/calibrator.py` | done | `MultiRouteCalibrator` (Šidák FWER), `ThresholdCalibrator`, `CalibrationEvidence` (summary / manifest / HTML+SVG report; prompt hashed by default — full 64-char digest — raw prompt opt-in via `include_prompt=True`); `scorer_identity=` recorded per route with automatic, conflict-checked `prompt_sha256`; mandatory advisory when the tail fallback engages |
| `src/cfar/monitor.py` | done | `DriftMonitor`, `DriftReport` (two-sample KS + Wasserstein against the stored raw H0 sample; legacy fingerprint-only manifests report distances only — `ks_pvalue is None`, no alarm) |
| `src/cfar/validation.py` | done | `validate_pfa` / `validate_from_texts` / `validate_from_dataset` — held-out PFA with exact Clopper-Pearson 95% limits and verdicts (`over_budget` / `conservative` / `inconclusive`; no global "validated" claim); split protection (multiset full-SHA-256 case-hash overlap refusal, order-invariant identical-sample detection at the scores level, `contaminated=None` when uncheckable); identity binding (manifest canonical SHA-256, recorded identity + prompt hash verified when supplied); `ValidationReport` JSON save/load; `plan_pfa` (sample-size planning, one/two-sided convention stamped on every output); `validate_system_pfa` / `validate_system_from_texts` (joint any-rate event as a single per-unit binomial, union-bound budget reported, cluster units via `cluster_ids=`); `SystemValidation` JSON save/load; `plan_power` (whole verdict distribution at candidate true PFAs under the two-sided CP convention, false-conservative surfaced as safety-critical); `export_report()` on `ValidationReport` / `SystemValidation` (self-contained HTML, CONTAMINATED / IDENTITY UNVERIFIED / INCONCLUSIVE banners, full 64-char manifest sha, escaped caller strings) |
| `src/cfar/fixedrule.py` | done | `validate_fixed_rule` (realized false-alarm + catch rates with exact CP limits on a fixed binary rule; optional `target_pfa=` verdict taxonomy; abstentions/empty denominators refuse with teaching errors; cluster any-aggregation; `rule_identity` / `data_hashes` recorded), `paired_fixed_rules` (two separate exact McNemar tests — benign and signal units — plus bootstrap CIs on the rate differences; zero discordants → `p=None`); both reports `summary()` / `to_dict()` / `save()` / `load()` (0.7.0) |
| `src/cfar/__main__.py` | done | `python -m cfar --help` / `--version` — terminal usage map (three entry levels) for humans and AI agents |
| `src/cfar/__init__.py` | done | Public API re-exports, `__version__` |
| `tests/` (14 files) | done | 356 tests: adapters, estimators, calibrator/gate, decision, monitor, harness, dataset, validation, predicate, fixedrule, diff, skill |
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
- [x] `compare_scorers(candidates, h0_texts, h1_texts, ...)` — calibrates every candidate on the same data under the same budget; ranks by macro H1 recall (`mean_h1_recall`), then fewest advisories; `micro_recall` (pooled) carries the Wilson 95% CI in `ScorerRanking` and the summary table (non-overlapping CIs suggest a difference; overlapping CIs are inconclusive — paired test planned for 0.5.0)
- [x] `calibrate_from_dataset` / `compare_scorers_on_dataset` — labeled datasets accepted directly (path or records); schema validated and H0/H1 partitioned by label
- [x] Prompt audit trail: `RouteArtifact.prompt` (manifest field, backward-compatible JSON); `calibrate_from_dataset(prompt=...)`, `compare_scorers_on_dataset(prompts={candidate: prompt})`, `MultiRouteCalibrator.calibrate(prompts={route: prompt})` — the threshold is only valid for the prompt that produced it, so changing the prompt makes the manifest visibly stale
- [x] Scorer identity through the comparison entry points: `compare_scorers(scorer_identity={candidate: {route: entries}})`, `compare_scorers_on_dataset(scorer_identity={candidate: entries})` — recorded per candidate for `verify_identity`
- [x] `ScorerComparison.best` / `.summary()` — winner access + fixed-width ASCII ranking table; each ranking carries the full `CalibrationEvidence`
- [x] Scorer output validation: 1-D, one score per text, failures wrapped in `ValidationError` with the candidate/route named
- [x] Same `ScoreFn` used offline and at runtime — the cutoff is derived from the scoring path that gates in production (model/prompt swaps behind the same interface are what `verify_identity` and `DriftMonitor` exist to catch)

### Estimators
- [x] Input contract: 1-D, n >= 30, finite, in `[0,1]`, non-constant; `0 < target_pfa < 0.5`
- [x] `empirical` — direct quantile + vectorized bootstrap 95% CI
- [x] `beta_montecarlo` — Beta MLE fit (`floc=0, fscale=1`), KS GOF, MC quantile
- [x] `evt_montecarlo` (default) — logit-space tail, GPD fit (`floc=0`), hybrid MC (empirical body + GPD tail); thin tails (< 10 exceedances) fall back explicitly to the empirical quantile, recorded via `tail_extrapolated=False` + `n_tail_exceedances`; when the requested tail is too thin and the 0.80-quantile fallback engages, `requested_tail_fraction` / `actual_tail_fraction` / `tail_fallback_used` record it (never silent); `tail_extrapolated` = target quantile in the modeled tail (Beta: beyond the sample), `model_based` = a fitted model participated — separate fields
- [x] `reference_pfa` — PFA of γ on the distribution it was derived from (renamed from `simulated_pfa`; property alias kept, legacy JSON key accepted on load)
- [x] Degenerate-tail and constant-input guards (`CalibrationError` / `ValidationError`)
- [x] Saturated-score behavior pinned by tests (LLM yes/no point masses at the [0, 1] bounds): partial saturation calibrates with the KS advisory firing on the misspecified tail; a fully tied tail raises `CalibrationError`; `empirical` returns the boundary quantile
- [x] Fast bootstrap CI via closed-form PWM GPD estimator (`c = 2 - 1/tau`, scipy POT convention)
- [x] Deterministic by default (`random_state=42`); accepts seed, `Generator`, or `None`

### Manifest & runtime gate
- [x] `RouteArtifact` frozen dataclass (threshold, CI, PFAs, KS p-value, H1 recall, 101-point `h0_quantiles` fingerprint, tail params, prompt, tail-extrapolation fields, scorer identity, raw `h0_sample`)
- [x] `CalibrationManifest.to_dict / save / load / from_dict` — JSON round-trip tested; pre-0.4 manifests (legacy `simulated_pfa` key, no 0.4 fields) load with defaults
- [x] `CalibrationManifest.verify_identity(expected, strict=False)` — diffs the deploying scorer identity against the recorded one; partial by default (only listed routes/keys checked — an empty list is not full verification), `strict=True` also reports calibrated routes absent from `expected` and recorded keys left unchecked
- [x] `RuntimeGate` — pre-cached `{route: threshold}` dict; `evaluate()` returns triggered routes ranked by score, `min_margin` filtering, unknown routes ignored
- [x] `RuntimeGate.evaluate_detailed()` — `GateReport` classifies triggered / unchecked-calibrated / unknown / invalid routes with a `complete` flag (fail-open visibility)
- [x] `RuntimeGate.evaluate(..., strict=True)` — raises on unchecked calibrated routes and on routes absent from the manifest; the fail-open guard for production gateways

### Calibration
- [x] `target_pfa` (scalar or per-route dict) XOR `system_pfa` — mutually exclusive, validated
- [x] Šidák FWER: `alpha_route = 1 - (1 - alpha_sys)^(1/M)`
- [x] `h1_recall = mean(h1 > gamma)`; advisories when recall < 0.90 or KS p < 0.05
- [x] Thin-tail advisory: EVT fallback to the empirical quantile (< 10 tail exceedances) is recorded (`tail_extrapolated=False`, `n_tail_exceedances`) and reported as a mandatory advisory
- [x] Tail-fallback advisory: when the requested tail is too thin and the 0.80-quantile fallback engages, a mandatory advisory reports the requested vs actual tail fraction
- [x] `scorer_identity=` — per-route identity entries (model, channel, dataset hash, ...) validated and recorded in the manifest; `prompt_sha256` computed by cfar and conflict-checked when a prompt is given
- [x] `CalibrationEvidence.summary()` — fixed-width ASCII table
- [x] `export_report()` — self-contained HTML, inline SVG histograms (H0/H1 + dashed γ line), no external resources; prompt rendered as SHA-256 by default, raw prompt only with `include_prompt=True` (may contain secrets/PII — opt in deliberately)

### Monitoring
- [x] `DriftMonitor.check()` — n >= 20 live scores vs the raw H0 sample stored in the manifest (genuine two-sample KS)
- [x] Two-sample KS + Wasserstein distance; `drift_detected = ks_pvalue < alpha` (default 0.01, per check)
- [x] Legacy fingerprint-only manifests (pre-0.4): distances reported, `ks_pvalue is None`, `drift_detected is None`, `baseline_kind == "fingerprint"` — no reusable p-value, no alarm on an unvalidated null

### Held-out validation (0.5.0)
- [x] `validate_pfa(manifest, heldout_h0_scores, *, h1_scores=)` — realized held-out PFA per route with exact Clopper-Pearson 95% limits; two-sided exact binomial p-value as descriptive output only
- [x] Verdicts from the CP limits: `over_budget` (lower > target), `conservative` (upper < target), `inconclusive` (otherwise — non-rejection is not proof of calibration); no global "validated" verdict; per-check family-wise caveat documented
- [x] `validate_from_texts` / `validate_from_dataset` — same three entry levels as calibration; optional held-out H1 gives recall with exact 95% limits
- [x] Split protection, text/dataset levels: full SHA-256 case hashes recorded per route at calibration (`h0_case_hashes` / `h1_case_hashes`, route coverage + 64-hex format + hash-count/sample-count consistency enforced at ingestion); validation intersects the MANIFEST-WIDE union of recorded hashes (H0+H1, all routes) with every held-out case — cross-route and cross-partition leakage both refuse, duplicates count; truncated hash lists refuse as manifest-integrity errors; `allow_overlap=True` stamps `contaminated=True` (verdicts descriptive only); hashes detect exact-case overlap only and are not anonymization
- [x] Split protection, scores level: order-invariant identical-sample detection vs the stored `h0_sample` AND `h1_sample` (calibration H1 samples now stored, with `n_h1_samples`); non-identical arrays do not prove zero overlap under ties, so raw-score validation reports `contaminated=None` unless an exact overlap is acknowledged — never `False`; partial score-value overlap reported as a separate descriptive count
- [x] Precedence `True > None > False`: detected overlap (allowed) is `True`; zero overlap with incomplete coverage is `None` — never `False`; `False` requires complete hash coverage and zero matches
- [x] Identity binding: report carries `manifest_sha256` (canonical JSON, stable across save/load); recorded scorer identity + prompt hash verified when supplied, mismatch refuses, unavailable says `identity_checked=False`; routes with no recorded identity are listed as `unverified_routes` (unverifiable by construction, not refused); `identity_checked=True` means all RECORDED identity verified
- [x] `ValidationReport.summary() / to_dict() / save() / load()` — JSON audit trail bound to the exact calibration
- [x] Validator validated: oracle-threshold control (false `over_budget` ~ nominal 2.5%), deliberate-overlap and wrong-identity controls, full sweep grid with MC uncertainty — `examples/heldout_validation_study.py`

### Planning (0.6.0)
- [x] `plan_pfa(target_pfa, *, n=, confidence=0.95, sided="two")` — zero-exceedance minimum n and max allowable exceedances at a planned n, exact Clopper-Pearson under the chosen convention
- [x] Convention is a field, not a footnote: `sided="two"` matches the validation verdicts (n=72 at 5%/95%; 13 at n=450); `sided="one"` gives the smaller bounds (59; 14) and is labeled "NOT the convention cfar verdicts use" — planning one-sided and certifying two-sided is a false certification
- [x] Anchors pinned by tests against `scipy.stats.beta` and against `_clopper_pearson` itself; independence + frozen-threshold assumptions stated in every summary

### System-level validation (0.6.0)
- [x] `validate_system_pfa(manifest, heldout_h0_scores, *, target_system_pfa=, cluster_ids=, allow_overlap=)` — certifies the joint any-route event: a single per-unit binomial, so exact CP limits need no cross-route independence assumption
- [x] `validate_system_from_texts(manifest, scorers, shared_h0_texts, ...)` — one shared benign stream scored by every route; manifest-wide hash-union split protection and identity verification as in `validate_from_texts`
- [x] Union-bound budget (sum of per-route targets) reported next to the target; the summary states when per-route calibration alone does not deliver the system budget
- [x] Cluster units: `cluster_ids=` declares the independent unit; a cluster exceeds when any of its cases fires; case-level certification with declared clusters is refused, not silently run
- [x] Target resolution: explicit `target_system_pfa=` > manifest `system_pfa` budget > refusal; raw-score level keeps the `contaminated=None` semantics (exact-sample match refuses / `allow_overlap=True` stamps `True`)

### Multi-route decisions (0.6.0)
- [x] `RuntimeGate.decide(scores, true_route=, *, policy="exactly_one", identity_verified=)` — explicit states: `correct_accept` / `wrong_accept` / `accept` (ungraded) / `abstain_zero` / `abstain_multiple` / `uncalibrated_route` / `invalid_identity`
- [x] State precedence: `invalid_identity` > `uncalibrated_route` > activation states; unknown routes scored, calibrated routes unscored, and invalid scores all classify as `uncalibrated_route` (fail-closed, same philosophy as the strict gate); triggered routes are reported even for uncertifiable decisions
- [x] Policies: `exactly_one` (default — multiple activations abstain, never false-execute) and `top_one` (resolve to the highest score; a tie at the top abstains)
- [x] `summarize_decisions(decisions)` — `DecisionReport` with per-state counts, coverage, accepted precision, wrong-acceptance rate (graded batches only), abstention / conflict / zero-activation rates; a single ungraded `accept` withholds the graded metrics instead of mixing production traffic with evaluation truth

### Paired comparison (0.6.0)
- [x] `paired_recall_test(evidence_a, evidence_b, *, cluster_ids=, n_bootstrap=, random_state=)` — exact McNemar (binomial test on discordant units) + percentile bootstrap CI on the recall difference; no discordant units reports `mcnemar_pvalue=None` ("nothing to test", not evidence of equality)
- [x] Cluster-aware: `cluster_ids=` (per route, aligned with that route's H1 cases) makes the unit the cluster (recalled when any of its cases fires); case-level exact tests on declared clusters are refused; coverage and length validated
- [x] `ScorerComparison.paired_recall()` — the decisive test between the two best candidates, named from the ranking; unpaired evidences (different routes or sizes) refuse

### Strict operator (0.7.0)
- [x] `cfar.predicate.exceeds(score, threshold)` — the one comparison operator; scalar and ndarray paths; equality is not exceedance
- [x] All 13 comparison sites refactored onto it: calibrator H1 recall, estimator reference PFAs (4), harness paired-recall hit vectors (2), validation exceedance counts (3), manifest gate + diff, decision
- [x] `RuntimeGate.exceeds(route, score)` — validates route name + score (numeric, bounded) before comparing; unknown route / non-numeric / out-of-range refuse
- [x] Cross-path consistency pinned by tests: `evaluate()`, `decide()`, and validation agree with `exceeds` on threshold-adjacent scores (`np.nextafter`)
- [x] Migration note in the module docstring and README: historical `>=` counts are not comparable with strict-`>` counts

### Fixed-rule validation (0.7.0)
- [x] `validate_fixed_rule(predictions, gold, *, target_pfa=, cluster_ids=, rule_identity=, data_hashes=)` — realized false-alarm and catch rates with exact CP limits; `target_pfa=` optional (given → the standard verdict taxonomy; omitted → intervals only, no pass/fail language)
- [x] Refusals teach: non-binary outcomes (abstentions, `-1`, `"unknown"`) refuse with the fix in the error; empty benign or signal denominators refuse ("a rate over nothing is misleading, not zero")
- [x] Cluster units: any-aggregation (a cluster fires when any case fired; mixed clusters are signal units), same philosophy as system validation
- [x] `rule_identity` / `data_hashes` recorded verbatim — the report says WHAT was measured on WHICH data
- [x] `paired_fixed_rules(a, b, gold, ...)` — two separate exact McNemar tests (benign units: false-alarm changes; signal units: catch changes); pooled discordants deliberately not run (they conflate FAR and catch changes); zero discordants → `p=None` ("nothing to test", not equality); bootstrap CIs on both rate differences
- [x] Multi-route fixed rules deferred (v1 is binary rules; recorded in the backlog)

### Power planning (0.7.0)
- [x] `plan_power(target_pfa, n, *, rates=, confidence=0.95)` — the whole verdict distribution (`over_budget` / `inconclusive` / `conservative`) at each candidate true PFA, under the two-sided CP convention the verdicts use; there are no one-sided verdicts in cfar, so there is no one-sided power to plan
- [x] Boundaries from `stats.beta.ppf` (over_budget from k≥33, conservative through k≤13 at n=450, target 5%); probabilities via `binom.sf` / `binom.cdf`; anchors pinned by tests (72.3290% detection of true 8% at n=450; 96.7693% at n=1000; false over_budget at true=target ≈1.95%)
- [x] False-conservative surfaced in the summary as the safety-critical column — the probability of certifying an over-budget rule as under budget
- [x] Default rate grid spans the target (`[target/2, 0.75·target, target, 1.5·target, 2·target]`); custom `rates=` validated

### Manifest diffing (0.7.0)
- [x] `compare_manifests(old, new, *, reference_scores=)` — deterministic facts only: per-route threshold/CI deltas, route adds/removes, changed fields (prompt, scorer, score_semantics, method, target_pfa, n_samples), both manifest hashes
- [x] `comparable=False` + reasons when score semantics / decision scope / estimator / target PFA / route set / prompt / scorer identity change — the facts are still reported; the flag says the threshold delta is not like-for-like
- [x] `reference_scores=` → decision-flip counting under the strict operator (manual-verification tests); unknown routes refuse
- [x] NO statistical claims: the CI-overlap interpretation was rejected — overlapping or non-overlapping bootstrap CIs establish nothing about "recalibration noise" or distinguishability; the summary says so

### HTML validation reports (0.7.0)
- [x] `ValidationReport.export_report(path)` / `SystemValidation.export_report(path)` — self-contained HTML (no external resources, no scripts), full 64-char manifest sha, per-route verdict table
- [x] Prominent banners: CONTAMINATED (red), IDENTITY UNVERIFIED (amber), INCONCLUSIVE (amber) — each honesty state is visible at a glance
- [x] All caller-supplied strings HTML-escaped (pinned by a `<script>`-injection test); raw texts and prompts never included; footer: "A validation report, not a certificate"

### Decision logging (0.7.0)
- [x] `RouteDecision.to_dict()` — state, accepted_route, triggered_routes (list), policy, true_route; JSON-ready
- [x] `DecisionReport.to_dict()` — n, graded, counts, all six rates; JSON-ready
- [x] README documents the full JSONL record pattern: schema + cfar versions, manifest SHA-256, pseudonymous case id, scores, identity result, fail-open reason

### Score contract (0.6.0)
- [x] `calibrate(..., score_semantics=)` — per-route string or mapping (e.g. `"normalized_choice"`, `"raw_logodds"`, `"cosine"`); recorded on `RouteArtifact`, round-tripped, legacy manifests default `None`; thresholds are not transferable across semantics
- [x] `calibrate(..., decision_scope=)` — manifest-level decision object (e.g. `"first_action_original_query"`); stateful reuse requires a state-aware scorer and recalibration
- [x] Both threaded through `calibrate_from_texts` / `calibrate_from_dataset`

---

## Last verification run

| Check | Result |
|---|---|
| `pytest -v` | **356 passed, 0 failed, 0 warnings** (~12 s, Python 3.14.7 / numpy 2.5.4 / scipy 1.18.1) |
| Strict operator (0.7.0) | 13 sites refactored onto `cfar.predicate.exceeds`; `gate.exceeds()` threshold semantics pinned via `np.nextafter` (a score one ULP above γ fires, γ itself does not); `evaluate()` / `decide()` / validation agree cross-path; the atom edge case (repeated scores at the threshold) counted by hand |
| Fixed rules (0.7.0) | hand-counted batch (2 false alarms, 3 caught) matches CP limits vs `scipy.stats.beta`; target → verdict, no-target → intervals-only language; abstention and empty-denominator refusals; cluster aggregation verified manually; paired rules: benign/signal McNemar run separately, identical rules → `p=None` "nothing to test" |
| Power planning (0.7.0) | `plan_power(0.05, 450)`: over_budget from 33 exceedances, conservative through 13 (matches `plan_pfa`'s two-sided bounds); true 8% detected 72.3290% at n=450 / 96.7693% at n=1000; false over_budget at true=target 1.95%; rows sum to 1 (direct-summation cross-check); false-conservative surfaced as safety-critical |
| Manifest diff (0.7.0) | threshold/CI deltas and changed fields verified against hand-built manifests; decision flips match manual `np.sum((ref > old) != (ref > new))` including the strict-operator edge (a score AT a threshold never flips); prompt/route-set/scope/estimator/semantics changes each flag `comparable=False` with the reason; unknown reference route refuses |
| HTML reports (0.7.0) | self-contained (no http/src/href/script), full 64-char sha present, all three banners appear exactly when their state holds, clean report shows none, `<script>alert(1)</script>` as a route name is escaped, system report carries the union-bound note |
| Planning anchors (0.6.0) | `plan_pfa(0.05)`: two-sided min n = 72, one-sided 59; at n=450 max exceedances 13 (upper 4.8894%) two-sided / 14 (4.8210%) one-sided — all reproduce `scipy.stats.beta.ppf` exactly and the two-sided bound equals `_clopper_pearson(13, 450)[1]`, i.e. the same limit the verdicts use |
| Decision taxonomy (0.6.0) | all seven states exercised: graded/ungraded accepts, both abstentions, both policies (incl. tie-at-top abstention), unknown/unscored/invalid routes → `uncalibrated_route`, `identity_verified=False` → `invalid_identity`; joint metrics verified by hand-counted batches |
| System validation (0.6.0) | any-route counts match manual computation; cluster aggregation (50 clusters of 4) matches per-cluster any-event; union bound equals the sum of per-route targets; identical-sample refusal + `allow_overlap=True` contamination; hash-union refusal on a reused calibration text; identity mismatch refuses |
| Paired comparison (0.6.0) | separated candidates (only_a=83, only_b=0) → exact McNemar p < 0.05, bootstrap CI [+0.61, +0.78] excludes zero; identical scorers → no discordants, p=None with the honest wording; cluster unit (30 clusters) aggregates correctly; unpaired evidences refuse |
| `pip install -e .` | OK — metadata + src layout valid |
| EVT accuracy (logit-normal, PFA 0.05) | γ = 0.838 vs analytic 0.8382; reference PFA = 0.050 (on the fitted model — not held-out validation) |
| Empirical / beta accuracy (Beta(2,8), PFA 0.05) | threshold within tolerance of `beta.ppf(0.95)`; reference PFA ≈ 0.05 |
| Calibration speed (EVT, n = 2000–5000) | ~120 ms per route (budget: < 250 ms) |
| `RuntimeGate.evaluate()` latency | < 0.1 ms per call (dict-cached lookup) |
| Drift detection (synthetic) | stationary → no drift (KS p = 0.93); shifted → drift flagged |
| `examples/email_bills.py` (2026-12-14) | End-to-end harness demo runs clean on the labeled JSON dataset: `compare_scorers` ranks embedding cosine (recall 1.00) over keyword overlap (0.635, 2 advisories) at 5% PFA; winner calibrated (γ = 0.562, CI [0.549, 0.563]); 6/6 heldout emails gated correctly vs labels; stationary live traffic clean (KS p = 1.00), shifted finance newsletters flagged (KS p = 8e-20). One honest KS tail advisory on the toy template data — the audit working as intended. |
| `examples/bank_orchestrator.py` (2026-12-16) | Multi-tool bank router (4 tools, Jinja2 prompt, near-miss negatives): calibrates under system_pfa=0.05, 10/10 held-out exact tool-set matches (incl. multi-tool and no-tool cases); drift detection flags lexically-shifted benign traffic (KS p = 9e-36) while clearing stationary traffic. |
| `examples/bank_orchestrator_models.py` (2026-12-16) | Real-model comparison on the bank dataset: d3-edge (Decision 3.0, 0.6B, native probability head) calibrates cleanly (mean recall 0.75, Wilson CI [0.67, 0.79]); mistral-small-latest via verbalized self-ratings is **uncalibratable** — constant H0 on 3/4 routes (cfar refuses, recorded as `ScorerFailure`); keyword stand-in wins on synthetic data (recall 0.86) but is circular by construction. Key finding: verbalized LLM self-ratings are a degenerate score channel; use native probability channels. |
| `examples/bank_three_levels.py` (2026-12-16) | Same bank task at all three entry levels: raw scores / texts + ScoreFn / labeled dataset produce **bit-identical gammas** on all 4 routes (level 3 receives the per-route Šidák share, matching `system_pfa`'s internal split); 10/10 held-out gating. |
| `examples/heldout_validation_study.py` (2026-12-22, 0.5.1) | **Validator validated.** Oracle control, EXACT binomial enumeration (deterministic, no MC noise): false `over_budget` 2.38% / 2.07% / 2.20% and false `conservative` 0.90% / 2.12% / 2.22% at n_heldout 200 / 1000 / 5000 — matching the nominal 2.5% per side (independently confirmed by external review: enumeration 2.08-2.38%, 5,000-rep MC 2.30% [1.92, 2.75]). Split controls: same-split, partial-overlap, cross-partition, and wrong-identity validation all REFUSED; matching identity verified. Sweep (3 distributions x 3 methods x n_cal {30, 100, 300, 1000} x n_heldout {200, 1000}, R=100/cell, every cell printed): at n_cal >= 1000 realized held-out PFA concentrates on target 0.05 (90% of reps in [0.025, 0.075]); at n_cal=30 it swings [0.015, 0.185] with 27-44% of calibrations landing `over_budget` — small calibration samples are not reliably calibrated. Saturated scores (10% point mass at 1.0): fitted methods give realized PFA 0.10 (100% `over_budget`, KS advisory ~100%) or Beta-MLE convergence failures; `empirical` gives a vacuous 0.0 (threshold at the point mass). Honest failure modes, printed as such. |

### Real-model validation (`examples/`, 2026-11-12) — historical, pre-0.4 terminology

> Superseded wording below: "PFA held exactly" means the *reference* PFA
> matched the target on the calibration distribution — near the target by
> construction, **not** independent held-out validation (see 0.4.0's
> `reference_pfa` rename). "Production-viable" was the assessment on that
> sample, not a guarantee. Kept as history.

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
- [x] Held-out PFA validation (0.5.0): `cfar.validation` — exact Clopper-Pearson verdicts, oracle-controlled; the study quantifies the small-n swing (realized PFA [0.015, 0.185] at n_cal=30 for a 5% target)
- [x] Validation/test partition protection (0.5.0): multiset case-hash overlap refusal at the text/dataset levels, order-invariant identical-sample detection at the scores level
- [x] Paired comparison tests for `compare_scorers` (0.6.0): `paired_recall_test` / `ScorerComparison.paired_recall()` — exact McNemar on discordant units, cluster-aware via `cluster_ids=`, paired bootstrap CI on the recall difference
- [ ] Sequential drift alarm budget — `DriftMonitor`'s `alpha` is per check; monitoring many routes or checking repeatedly inflates the family-wise alarm rate (0.6.0)
- [x] System-PFA validation (0.6.0): `validate_system_pfa` / `validate_system_from_texts` certify the joint any-route rate as a single per-unit binomial (no cross-route independence needed), with the union-bound budget reported and cluster units supported
- [ ] Held-out verdicts are per-route per-check; a family-wise verdict procedure (Šidák-corrected validation) is not implemented — the joint any-route check (0.6.0) covers the system-level false-alarm question, not the family-wise flag rate across many separate checks
- [ ] `beta_montecarlo` bootstrap CI uses the empirical quantile bootstrap (no per-resample Beta refit) — documented trade-off for speed
- [ ] EVT bootstrap CI uses a semi-analytic mixture quantile (PWM refit) rather than a full MC per resample — documented trade-off for speed
- [ ] KS p-values with fitted parameters are approximate (standard GOF caveat)
- [ ] Example demos label routes by dataset provenance (heuristic ground truth, not per-query human annotation)
- [ ] KB-route decision model in the demos is weak (embedding similarity to a single description); needs a stronger router (few-shot LLM, better descriptions, or a trained head) — cfar's audit quantifies the gap rather than hiding it
- [ ] Cluster-aware inference is unit-redefinition only: cfar aggregates to a declared cluster unit and runs exact CP there; it does not detect clusters itself, and asymptotic cluster-robust variance methods are deliberately out of scope (exact finite-sample philosophy)
- [ ] `to_dict()` covers the decision half of the log record; the full JSONL record (schema/cfar versions, manifest SHA, case id, identity result, fail-open reason) is the caller's job — the README documents the pattern (0.7.0)
- [ ] Multi-route fixed rules: `validate_fixed_rule` is binary v1; a rule that fires per route (with route-specific false-alarm rates) is deferred (reviewer amendment, 0.7.0)
- [ ] Possible future work: ruff/mypy config, trusted publishing (PyPI), project-scoped API token

---

## Changelog

### 0.7.0 — 2026-12-28
The operations release: the strict operator, fixed rules, power planning, manifest diffing, and honest HTML reports. Scope converged with an external reviewer over a contested scope document; all amendments accepted (certification language narrowed out of `validate_fixed_rule`, `passes()` renamed `exceeds()`, `compare_manifests` cut to deterministic facts — the CI-overlap interpretation was rejected as an overclaim cfar scrubbed in 0.4.0 — and the docs gained the CI-regression policy, the fail-policy matrix, and the H0/H1 labeling doctrine).

- **`cfar.predicate.exceeds` — the one strict operator.** cfar calibrates `P(score > γ | H0)`; every comparison now goes through a single function (13 sites refactored: calibrator, estimators, harness, validation, manifest, decision). `score == threshold` is not exceedance. `RuntimeGate.exceeds(route, score)` validates before comparing. Migration note: historical `>=` counts are not comparable with strict-`>` counts.
- **`validate_fixed_rule` / `paired_fixed_rules`** — measurement for rules you did not calibrate (keyword filters, blocklists, LLM JSON-verdict routers): realized false-alarm + catch rates with exact CP limits, optional verdict taxonomy, cluster any-aggregation, `rule_identity` + `data_hashes` recorded. Abstentions and empty denominators refuse with teaching errors. Paired comparison runs McNemar separately within benign and signal units — pooled discordants conflate FAR and catch changes; zero discordants is `p=None`, not equality. No certification language: a fixed rule is measured, never certified.
- **`plan_power`** — the whole verdict distribution at candidate true PFAs, under the two-sided CP convention the verdicts use (no one-sided power exists in cfar). False-conservative is surfaced as the safety-critical column. Anchors: true 8% at target 5% detected 72.3% / 96.8% at n=450 / 1000; false over_budget at true=target ≈1.95%.
- **`compare_manifests`** — deterministic artifact diff: threshold/CI deltas, route adds/removes, changed fields, both hashes, `comparable=False` reasons, decision flips on `reference_scores=` (strict operator). Facts only — no "within noise" or "distinguishable" claims; operational impact needs fresh paired validation.
- **HTML validation reports** — `export_report()` on both report types: self-contained, prominent CONTAMINATED / IDENTITY UNVERIFIED / INCONCLUSIVE banners, full 64-char manifest sha, escaped caller strings, "a validation report, not a certificate" footer.
- **Decision logging** — `RouteDecision.to_dict()` / `DecisionReport.to_dict()` (JSON-ready); README documents the full JSONL record pattern (schema + cfar versions, manifest SHA, pseudonymous case id, identity result, fail-open reason).
- **Docs** — README gains: the strict operator + migration note, H0/H1 labeling doctrine (block-gate vs routing-gate assignments; deployment distribution; near-misses; separate stress sets), CI gate-regression policy (`over_budget` fails; `inconclusive` fails or needs a per-release, named-owner, expiring waiver; frozen set = regression evidence, not confirmatory validation), boot-time verification + the fail-policy matrix keyed to `decision_scope` (fail-open for optimization gates, fail-closed for guardrails, fail-fast on identity mismatch), decision logging, fixed rules, manifest diffing, power planning, and five new API-map rows. Also repaired 15 em-dashes mangled into a literal `{em}` placeholder in the v0.6.0 README.
- +67 tests (356 total): predicate (13), fixed rules (22), power planning (8), manifest diff (14), HTML export (6), to_dict round-trips (4).

### 0.6.0 — 2026-12-23
The multi-route release: what six independently calibrated routes do *as a system* is now measurable, decidable, and plannable. Scope converged with an external reviewer after a contested triage: every "already implemented" claim was verified against source before being accepted, and the reviewer's statistical reference points were reproduced — exposing a convention trap this release closes (their one-sided 95% anchors — n=59, x≤14 at n=450 — are valid mathematics but do not govern cfar's two-sided verdicts, under which the answers are n=72 and x≤13).

- **`plan_pfa`** — sample-size planning before data collection: zero-exceedance minimum n and max allowable exceedances at a planned n, with the confidence convention stamped on every output (`sided="two"` matches the verdicts; `sided="one"` is labeled as NOT the verdict convention). Planning one-sided and certifying two-sided is a false certification; the anchors (72/59; 13/14 at n=450) are pinned by tests against `scipy.stats.beta`.
- **`validate_system_pfa` / `validate_system_from_texts`** — the joint any-route event ("does any route fire on a benign case?") certified as a single per-unit binomial: exact Clopper-Pearson limits with no cross-route independence assumption. The union-bound budget (sum of per-route targets) is reported next to the system target, and the summary states when per-route calibration alone does not deliver the budget. Cluster units via `cluster_ids=` (a cluster exceeds when any of its cases fires); case-level certification with declared clusters is refused. Texts level keeps the manifest-wide hash-union split protection and identity verification.
- **`RuntimeGate.decide()` + `summarize_decisions`** — explicit multi-route decision states (`correct_accept` / `wrong_accept` / `accept` / `abstain_zero` / `abstain_multiple` / `uncalibrated_route` / `invalid_identity`) under a configurable policy (`exactly_one` default: multiple activations abstain, never false-execute; `top_one`: resolve to the top score, tie abstains). Uncertifiable decisions (unknown route scored, calibrated route unscored, invalid score, failed identity) are states, not silent passes. Joint metrics: coverage, accepted precision, wrong-acceptance, abstention, conflict, zero-activation rates — graded metrics withheld for ungraded batches.
- **`paired_recall_test` / `ScorerComparison.paired_recall()`** — the decisive scorer comparison: exact McNemar on the discordant units + a percentile bootstrap CI on the recall difference, cluster-aware via `cluster_ids=` (case-level exact tests on declared clusters are refused). No discordant units reports `mcnemar_pvalue=None` with honest wording — indistinguishable is not equal.
- **Score contract recorded** — `calibrate(..., score_semantics=)` per route (`"normalized_choice"`, `"raw_logodds"`, `"cosine"`, ...; thresholds are not transferable across semantics) and `calibrate(..., decision_scope=)` on the manifest (e.g. `"first_action_original_query"`; stateful reuse requires recalibration). Both round-trip; legacy manifests default `None`.
- **Docs** — README gains: Planning, System-level validation, Multi-route decisions, Guarantees vs responsibilities (library guarantees vs operator jobs: semantic disjointness, unit definition, safety screening, everything downstream of the gate), and the cluster/sibling limitation (hash union catches literal reuse, not paraphrase families). New module `cfar.decision`.
- +74 tests (289 total): planning anchors vs scipy, all seven decision states + both policies + hand-counted joint metrics, any-route counting + cluster aggregation + union bound + refusals, paired McNemar (separated / no-discordant / cluster / unpaired), score-contract round-trips and legacy defaults.

### 0.5.1 — 2026-12-22
Review-response patch for 0.5.0: an external audit found the split-protection promise was not yet trustworthy. All six findings were verified with executable repros before fixing; every fix has a regression test.

- **Split protection is now manifest-wide.** Held-out cases (H0 and H1, all routes) are checked against the union of ALL recorded calibration hashes (H0 and H1, all routes) — cross-route and cross-partition leakage both refuse. Previously the check was partition-paired (held-out H0 vs calibration H0 only), so a calibration H0 case relabeled as held-out signal passed cleanly.
- **Raw-score validation no longer claims cleanliness.** Non-identical arrays do not prove zero overlap under ties: `contaminated` is `None` unless an exact overlap is acknowledged (order-invariant identical-sample match, now also run on the H1 partition against the newly stored `h1_sample` + `n_h1_samples`).
- **Precedence `True > None > False`.** `None` means no overlap was found but coverage is incomplete (legacy manifests, raw-score calibration); `False` requires complete hash coverage and zero matches.
- **Hash validation beyond format.** `calibrate()` enforces route coverage (a missing route is rejected, not silently empty), 64-lowercase-hex format, sorting on ingestion, and hash-count/sample-count consistency; validation refuses truncated hash lists as manifest-integrity errors.
- **`validate_from_dataset` rejects multi-route manifests** with a clear error (previously a raw `KeyError`); it is the single-route entry point.
- **Mixed-manifest identity handling fixed.** Routes with no recorded identity are listed as `unverified_routes` (unverifiable by construction, not refused); unknown routes in the supplied identity remain errors; `identity_checked=True` means all recorded identity verified.
- **Oracle control upgraded to exact binomial enumeration** (deterministic): false `over_budget` 2.38% / 2.07% / 2.20% at n_heldout 200 / 1000 / 5000, matching the nominal 2.5% per side — the R=100 MC control that reported 6% in one cell was small-sample noise (externally confirmed: 5,000-rep MC 2.30%, Wilson [1.92, 2.75]).
- **Claims:** README split-protection paragraph rewritten to the union semantics; the Šidák section no longer claims score correlation makes the budget conservative (tail-event dependence is what matters); summary wording distinguishes "not established" from "not checked".
- +21 tests (215 total), one per finding plus amendment-specific regressions.

### 0.5.0 — 2026-12-22
The scientific-gap release: independent held-out PFA validation and split protection. Design corrections from review were incorporated before coding: exact Clopper-Pearson verdicts (not test/CI mixing), full multiset case hashes, `contaminated=None` semantics, canonical-JSON manifest binding, and a validator-validating study.

- **New module `cfar.validation`** — the third verb (`validate_*`), same three entry levels as calibration: `validate_pfa` (raw held-out scores), `validate_from_texts` (texts + ScoreFn), `validate_from_dataset` (labeled held-out file). Per route: realized held-out PFA, exact Clopper-Pearson 95% limits, two-sided exact binomial p-value (descriptive only), optional held-out recall with exact limits.
- **Verdicts from the CP limits, coherently:** `over_budget` (lower limit above target), `conservative` (upper limit below), `inconclusive` (otherwise — non-rejection is not proof of calibration). No global "validated" verdict; per-route checks are per-check with the family-wise caveat documented.
- **Split protection.** Text/dataset levels: cfar records a full SHA-256 hash per calibration case (`h0_case_hashes` / `h1_case_hashes` in the manifest, threaded through all four text/dataset entry points); validation refuses any multiset overlap (duplicates counted), `allow_overlap=True` stamps `contaminated=True` with descriptive-only verdicts. Scores level: order-invariant identical-sample detection vs the stored H0 sample; partial score-value overlap reported separately (ambiguous under ties). Uncheckable overlap is `contaminated=None` — never `False`. Hashes detect exact-case overlap only, not near-duplicates, and are not anonymization.
- **Scorer binding.** `CalibrationManifest.canonical_sha256()` hashes the canonical JSON (stable across save/load); every report carries it. Text/dataset validation verifies the recorded scorer identity and prompt hash when supplied — a mismatch refuses; unavailable says `identity_checked=False`.
- **`ValidationReport`** — `summary()` (with contamination/identity honesty lines), `to_dict()`, `save()`/`load()` JSON audit trail.
- **Validator validated** (`examples/heldout_validation_study.py`, R=100, seeded, every cell printed): oracle-threshold control shows false `over_budget` rates of 1-6% per cell (Wilson CIs) against the nominal 2.5%; same-split, partial-overlap, and wrong-identity controls all refuse correctly. The sweep quantifies the honest story: n_cal >= 1000 concentrates realized PFA on target; n_cal = 30 swings [0.015, 0.185] with 27-44% `over_budget`; saturated scores break the fitted methods (realized PFA 0.10, 100% `over_budget`, KS advisories ~100%, Beta-MLE convergence failures) while `empirical` yields a vacuous 0.0.
- README: "Held-out validation" section with the study numbers; naming rule now three verbs; API map and usage map updated. `python -m cfar` lists the validate entry points.
- +33 tests (194 total): CP limits vs the exact formula, verdict boundaries, identical/reordered sample refusal, multiset duplicate counting, legacy `None` semantics, identity matching/refusal/partial coverage, manifest-hash stability, report roundtrip, dataset-level same-split refusal.

### 0.4.1 — 2026-12-22
Review-response patch: an external post-release audit of 0.4.0 found edge cases the changelog did not cover, including two that contradicted the new documentation. All ten findings were verified locally before fixing.

- **EVT no longer silently changes the requested tail.** When the requested tail has fewer than 10 exceedances and the 0.80-quantile fallback engages (e.g. n=100, tail_fraction=0.05 → GPD fitted on a 20% tail), the result now records `requested_tail_fraction`, `actual_tail_fraction`, and `tail_fallback_used`, and the calibrator attaches a mandatory advisory naming both fractions.
- **`tail_extrapolated` no longer overclaims.** It is now True only when the target quantile lies inside the modeled tail (EVT: `target_pfa < actual_tail_fraction`; Beta: quantile beyond the observed sample). A body quantile (e.g. target_pfa=0.20 with a 10% tail) is `tail_extrapolated=False`. New `model_based` field records whether a fitted model participated at all — the two are not synonyms.
- **`verify_identity` no longer gives false confidence.** Documented as a partial check by default (an empty list means "everything I checked matches", not "fully verified"); `strict=True` also reports calibrated routes absent from the expected identity and recorded keys left unchecked.
- **`prompt_sha256` is conflict-checked.** cfar always computes the hash from the recorded prompt; a caller-supplied `prompt_sha256` that disagrees raises `ValidationError` (previously recorded verbatim).
- **Legacy drift reports carry no p-value.** Fingerprint baselines now return `ks_pvalue=None` (previously a real-looking number computed against ordered quantiles — not a valid null). Distances only, as documented.
- **Strict gate rejects unknown routes.** `evaluate(..., strict=True)` now raises when the score mapping contains routes absent from the manifest (deployment inconsistency), in addition to unchecked calibrated routes.
- **HTML report shows the full 64-char prompt digest** (previously the first 16 hex chars, labeled "Prompt SHA-256" without saying it was truncated).
- **`scorer_identity` threaded through `compare_scorers`** (`{candidate: {route: entries}}`) **and `compare_scorers_on_dataset`** (`{candidate: entries}`), closing the doc/code gap the STATUS harness row implied.
- **Claim sweep completed:** README "holds the false-alarm budget exactly" → "enforces the budget on the calibration distribution; validate on held-out H0"; "non-overlapping CIs imply separation" → "suggest a difference; use a paired test for inference" (summary line, README, STATUS checklist); STATUS historical verification entries ("PFA held exactly", "production-viable") marked superseded with the reference-PFA caveat; "the cutoff cannot drift" checklist item softened.
- +14 tests (161 total).

### 0.4.0 — 2026-12-22
Correctness, honest interfaces, release safety. Responds to an external code review that found real bugs; every claim in README/STATUS was re-audited against the code.

- **Fixed: `ScorerComparison.summary()` crashed when every candidate failed** (empty rankings hit a budget lookup on `rankings[0]`). The budget line now renders "unset (no calibratable candidate)" and the failure list still names each candidate.
- **Fixed: `CalibrationManifest.from_dict` crashed on legacy manifests** (eager `item["simulated_pfa"]` evaluation even when `reference_pfa` was present). Explicit key check; pre-0.4 manifests load with defaults.
- **Renamed: `simulated_pfa` → `reference_pfa`** everywhere (estimator results, route artifacts, reports). The old name overclaimed: the value is the PFA of γ on the distribution it was derived from — near the target by construction, not independent validation. Property alias kept; legacy JSON key accepted on load.
- **EVT thin tails are explicit, not decorated.** Fewer than 10 tail exceedances now fall back *explicitly* to the empirical quantile (previously a silent 0.80-quantile fallback inside the tail extraction), recorded via `tail_extrapolated=False` + `n_tail_exceedances`, with a mandatory calibrator advisory.
- **Drift monitoring is now a genuine two-sample test.** The manifest stores the raw H0 sample (`h0_sample`); `DriftMonitor.check()` runs two-sample KS against it. Legacy fingerprint-only manifests report distances but raise no alarm (`drift_detected is None`, `baseline_kind == "fingerprint"`) — a fingerprint is not a validated null. `alpha` documented as per check; labeled-H0 acquisition guidance in the module docstring and README.
- **Scorer identity + deployment verification.** `calibrate(..., scorer_identity={route: {...}})` records arbitrary identity entries (model, channel, dataset hash); `prompt_sha256` is added automatically when a prompt is given. `CalibrationManifest.verify_identity(expected)` diffs what you are about to deploy against what was calibrated and returns every mismatch.
- **Gate fail-open guard.** `RuntimeGate.evaluate_detailed()` returns a structured `GateReport` (triggered / unchecked-calibrated / unknown / invalid routes, `complete` flag); `evaluate(..., strict=True)` raises when a calibrated route received no score.
- **Recall estimands split.** `ScorerRanking.mean_h1_recall` is documented as macro (each route counts equally); new `micro_recall` is the pooled estimate, and the Wilson 95% CI attaches to micro only. The summary's CI sentence was corrected: non-overlap implies separation, overlap is inconclusive (use a paired test — 0.5.0).
- **HTML report: prompt hashed by default.** `export_report(path)` renders the prompt's SHA-256; the raw prompt requires `include_prompt=True` (it may contain secrets or PII — opt in deliberately).
- **Claim sweep (README/STATUS):** "never touches text" now states the recorded-prompt exception; "the cutoff can never drift" softened; "the budget already covers it" carries the Šidák independence caveat; drift section documents labeled-H0 requirements, per-check alpha, and the legacy no-alarm behavior.
- **CI (`.github/workflows/ci.yml`):** pytest on Python 3.10–3.13, `python -m build` + `twine check`, clean-install smoke test (`pip install dist/*.whl` into a fresh venv, import + version check).
- +22 tests (147 total).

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

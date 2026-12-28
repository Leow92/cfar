"""Minimal cfar routing skeleton: right-tool gating for an agent orchestrator.

Adapt TOOLS, the scorer, and the datasets to your system. The scorer must
read the model's NATIVE probability channel (logits / logprobs / cosine) —
never a verbalized self-rating. Requires: pip install cfar numpy.
"""

from cfar import (
    RuntimeGate,
    DriftMonitor,
    CalibrationManifest,
    compare_scorers,
    calibrate_from_texts,
    plan_pfa,
    summarize_decisions,
    validate_from_texts,
    validate_system_from_texts,
)

# 1. Routes = decisions: one per tool. H0 = queries that should NOT fire it
#    (include near-misses from sibling tools!); H1 = queries that should.
TOOLS = {
    "search": {
        "h0": [...],  # benign + near-miss queries (>= 300 recommended)
        "h1": [...],  # queries that genuinely need search
    },
    "calculator": {"h0": [...], "h1": [...]},
    # ...
}

# 2. The scorer: your model composed with a cfar adapter, e.g.
#    lambda texts: from_cosine(model.encode(texts) @ tool_description_emb)
def score_fn(texts):
    raise NotImplementedError("compose your model's native channel here")


def main() -> None:
    h0_texts = {tool: spec["h0"] for tool, spec in TOOLS.items()}
    h1_texts = {tool: spec["h1"] for tool, spec in TOOLS.items()}

    # 3. Plan the held-out sample BEFORE collecting it (two-sided is the
    #    convention cfar verdicts use; the plan labels its convention).
    plan = plan_pfa(0.05)
    print(plan.summary())  # e.g. zero-exceedance minimum: n = 72
    # print(plan_power(0.05, 450).summary())  # what will I detect?

    # 4. Compare candidate scorers at the same budget; paired_recall() is
    #    the decisive test between the top two.
    comparison = compare_scorers(
        {"embedding": score_fn}, h0_texts, h1_texts, system_pfa=0.05,
    )
    print(comparison.summary())
    # print(comparison.paired_recall().summary())

    # 5. Calibrate the winner: system_pfa splits the budget across tools;
    #    record the score contract and the decision scope.
    evidence = calibrate_from_texts(
        {"search": score_fn, "calculator": score_fn},
        {tool: TOOLS[tool]["h0"] for tool in ("search", "calculator")},
        h1_texts={tool: TOOLS[tool]["h1"] for tool in ("search", "calculator")},
        system_pfa=0.05,
        scorer_identity={"search": {"model": "your-model", "channel": "cosine"}},
        score_semantics="cosine",
        decision_scope="first_action_original_query",
    )
    evidence.save_manifest("manifest.json")

    # 6. Validate on a HELD-OUT split (cfar refuses calibration overlap):
    #    per route AND system-level (does ANY route fire on a benign query?).
    manifest = CalibrationManifest.load("manifest.json")
    report = validate_from_texts(
        manifest, score_fn,
        {tool: heldout_h0[tool] for tool in manifest.routes},  # fresh queries
        scorer_identity={"search": {"model": "your-model", "channel": "cosine"}},
    )
    print(report.summary())  # inconclusive != validated; read the verdicts
    # report.export_report("validation.html")  # self-contained HTML
    system_report = validate_system_from_texts(
        manifest, score_fn, shared_heldout_benign,  # one stream, every route
        # cluster_ids=...,  # declare the unit for sibling/paraphrase queries
    )
    print(system_report.summary())

    # 7. Decide + monitor in production: explicit states, abstention is a
    #    valid outcome; multiple activations abstain, never false-execute.
    gate = RuntimeGate.from_manifest("manifest.json")
    # decision = gate.decide({"search": 0.91, "calculator": 0.64})
    # print(decision.state, decision.accepted_route)
    # gate.exceeds("search", 0.91)  # the strict operator: score > gamma
    # json.dumps(decision.to_dict())  # decision-log half of a JSONL record
    # batch_report = summarize_decisions([gate.decide(s) for s in batch])
    # print(batch_report.summary())

    # 8. Monitor labeled benign traffic; drift means recalibrate.
    monitor = DriftMonitor.from_manifest("manifest.json")
    # report = monitor.check("search", live_benign_scores)


if __name__ == "__main__":
    main()

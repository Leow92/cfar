"""The bank assistant at all three cfar entry levels.

Same task, same scorer, same data as ``bank_orchestrator.py`` — but
entering cfar three ways:

  Level 1  raw scores       ``MultiRouteCalibrator.calibrate(h0_scores)``
  Level 2  texts + ScoreFn  ``calibrate_from_texts(scorers, h0_texts)``
  Level 3  labeled dataset  ``calibrate_from_dataset(scorer, "bank_*.json")``

Levels 2 and 3 internally reduce to level 1: cfar runs your scorer over
the texts and partitions your labels, then runs the same calibration. This
demo verifies that — all three levels produce identical gammas.

One budget note: the dataset level is per-route (one ``{"case", "label"}``
file per route), so each route receives its Sidak share of the system
budget, ``target_pfa = 1 - (1 - system_pfa) ** (1 / n_routes)`` — the same
split ``system_pfa=`` performs internally for a multi-route calibration.

Deterministic stand-in scorer (no model, no API, no network).

Run:
    python examples/bank_three_levels.py
"""

from __future__ import annotations

import json
from pathlib import Path

from cfar import (
    MultiRouteCalibrator,
    RuntimeGate,
    calibrate_from_dataset,
    calibrate_from_texts,
)

from bank_orchestrator import (
    DATASET_PATH,
    HELDOUT,
    ORCHESTRATOR_PROMPT,
    TOOLS,
    make_cases,
    make_tool_scorer,
)

SYSTEM_PFA = 0.05
DATA_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR = Path(__file__).resolve().parent / "output" / "bank_three_levels"


def main() -> None:
    # --- the bank task: labeled cases, per-route partition, scorers -------
    if not DATASET_PATH.exists():
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATASET_PATH.write_text(
            json.dumps(make_cases(n=40, seed=5), indent=2), encoding="utf-8"
        )
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    print(f"bank task: {len(cases)} labeled cases, {len(TOOLS)} tool routes")

    h0_texts = {t: [c["case"] for c in cases if t not in c["tools"]] for t in TOOLS}
    h1_texts = {t: [c["case"] for c in cases if t in c["tools"]] for t in TOOLS}
    scorers = {t: make_tool_scorer(t) for t in TOOLS}
    prompts = {
        t: ORCHESTRATOR_PROMPT.render(tools=TOOLS, tool_name=t, query="<user query>")
        for t in TOOLS
    }

    # --- LEVEL 1: raw scores -----------------------------------------------
    # You already ran the scorer yourself (any model, any pipeline) and
    # hold bounded [0, 1] score arrays. cfar never sees texts or models.
    print("\nLEVEL 1 - raw scores: you bring the arrays")
    h0_scores = {t: scorers[t](h0_texts[t]) for t in TOOLS}
    h1_scores = {t: scorers[t](h1_texts[t]) for t in TOOLS}
    level1 = MultiRouteCalibrator(system_pfa=SYSTEM_PFA).calibrate(
        h0_scores, h1_scores=h1_scores, prompts=prompts
    )
    print(level1.summary())

    # --- LEVEL 2: texts + ScoreFn -------------------------------------------
    # Same scorer, but cfar runs it over the texts for you. The prompt is
    # recorded per route: the threshold is only valid for the prompt that
    # produced it.
    print("\nLEVEL 2 - texts + ScoreFn: cfar runs the scorer for you")
    level2 = calibrate_from_texts(
        scorers, h0_texts, h1_texts, system_pfa=SYSTEM_PFA, prompts=prompts
    )
    print(level2.summary())

    # --- LEVEL 3: labeled dataset --------------------------------------------
    # One {"case", "label"} JSON file per route; cfar validates the schema
    # and partitions H0 (benign) / H1 (signal) by label. The dataset level
    # is per-route, so each route gets its Sidak share of the budget.
    print("\nLEVEL 3 - labeled dataset: cfar partitions by label (per route)")
    alpha_route = 1.0 - (1.0 - SYSTEM_PFA) ** (1.0 / len(TOOLS))
    print(f"  per-route Sidak share of system_pfa={SYSTEM_PFA}: "
          f"target_pfa={alpha_route:.4f}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    level3_gamma: dict[str, float] = {}
    for tool in TOOLS:
        records = [
            {
                "case": c["case"],
                "label": "needs_tool" if tool in c["tools"] else "benign",
            }
            for c in cases
        ]
        path = DATA_DIR / f"bank_{tool}.json"
        path.write_text(json.dumps(records, indent=2), encoding="utf-8")
        evidence = calibrate_from_dataset(
            scorers[tool], path,
            route=tool, signal_label="needs_tool",
            prompt=prompts[tool], target_pfa=alpha_route,
        )
        level3_gamma[tool] = evidence.thresholds[tool]
        print(f"  {tool:13s} dataset={path.name}  gamma={level3_gamma[tool]:.4f}")

    # --- the three levels converge -------------------------------------------
    print("\nall three levels agree on gamma:")
    print(f"  {'route':13s} {'level 1':>9s} {'level 2':>9s} {'level 3':>9s}")
    for tool in TOOLS:
        g1 = level1.thresholds[tool]
        g2 = level2.thresholds[tool]
        g3 = level3_gamma[tool]
        status = "OK" if g1 == g2 == g3 else "MISMATCH"
        print(f"  {tool:13s} {g1:9.4f} {g2:9.4f} {g3:9.4f}  {status}")

    # --- runtime is the same at every level: the manifest ---------------------
    manifest_path = level1.save_manifest(OUT_DIR / "manifest.json")
    gate = RuntimeGate.from_manifest(manifest_path)
    print("\nruntime gate (from the level-1 manifest) on held-out bank queries:")
    exact = 0
    for query, expected in HELDOUT:
        scores = {t: float(scorers[t]([query])[0]) for t in TOOLS}
        triggered = gate.evaluate(scores)
        ok = set(triggered) == set(expected)
        exact += ok
        print(f"  {'OK ' if ok else 'MISS'} expected={expected or ['<none>']}")
        print(f"      triggered={triggered or []}  "
              f"({', '.join(f'{t}={scores[t]:.2f}' for t in TOOLS)})")
    print(f"  exact tool-set match: {exact}/{len(HELDOUT)}")


if __name__ == "__main__":
    main()

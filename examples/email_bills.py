"""Classify emails: is this email about a bill? — end-to-end cfar walkthrough.

One script, the whole library, zero ML dependencies. The story:

  1. DATASETS    examples/data/emails_bills*.json — labeled records
                 {"case", "label"}; cfar's load_dataset() validates the
                 schema, and the dataset entry points partition H0/H1 by
                 label themselves. Workflow roles are separate files:
                 calibration / heldout / live / drift
  2. SCORERS     candidates turn emails into [0, 1] confidence scores —
                 here two task prompts for the same embedder plus a keyword
                 baseline. The prompt is a first-class dial: it determines
                 the score distribution, so the threshold is only valid for
                 the prompt that produced it
  3. COMPARE     compare_scorers_on_dataset() ranks the candidates by
                 bill-recall at a fixed 5% false-alarm budget — no more
                 guessing which prompt / model / heuristic separates best
  4. CALIBRATE   calibrate_from_dataset() turns the winning scorer + the
                 dataset into a threshold gamma, a JSON manifest (with the
                 winning prompt recorded for the audit trail), and an HTML
                 audit
  5. RUNTIME     RuntimeGate.evaluate() classifies the heldout split
                 (accuracy checked against the ground-truth labels)
  6. DRIFT       DriftMonitor.check() compares live benign traffic against
                 the calibration fingerprint: stationary split stays clean,
                 the shifted drift split is flagged

The only thing you must bring is a ScoreFn: a callable mapping a batch of
texts to bounded [0, 1] scores, usually your model composed with a cfar
adapter::

    score_fn = lambda emails: from_cosine(model.encode(emails) @ desc_emb)
    score_fn = lambda emails: from_logits(llm_yes_logodds(emails))

Here the "model" is a tiny deterministic hashing embedder so the demo runs
anywhere; in production swap in sentence-transformers or an LLM (see
real_model_router.py / embedding_router.py for those patterns). The datasets
are generated on first run by examples/make_email_dataset.py and cached under
examples/data/ (gitignored, like all demo data in this repo).

Run:
    python examples/email_bills.py
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

from cfar import (
    DriftMonitor,
    RuntimeGate,
    calibrate_from_dataset,
    compare_scorers_on_dataset,
    from_cosine,
    load_dataset,
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
CALIBRATION_PATH = DATA_DIR / "emails_bills.json"
HELDOUT_PATH = DATA_DIR / "emails_bills_heldout.json"
LIVE_PATH = DATA_DIR / "emails_bills_live.json"
DRIFT_PATH = DATA_DIR / "emails_bills_drift.json"
OUT_DIR = HERE / "output" / "email_bills"

ROUTE = "bills"
# The task description ("prompt") is user-provided: it shapes the score
# distribution, and sometimes the prompt must change rather than the
# threshold. Compare prompts like any other candidate, and record the
# winner in the manifest.
DETAILED_PROMPT = ("an email about a bill, invoice, statement, receipt, "
                   "payment, amount, premium, or utility charge that is "
                   "due or overdue")
VAGUE_PROMPT = "an email about a bill or payment"


# --------------------------------------------------------------------------
# 1. DATASETS — labeled {"case", "label"} records, one file per workflow role
# --------------------------------------------------------------------------

def ensure_datasets() -> None:
    """Generate the labeled datasets on first run (deterministic, no network)."""
    if not CALIBRATION_PATH.exists():
        print(f"{CALIBRATION_PATH.name} missing - generating the datasets first "
              "(see examples/make_email_dataset.py) ...")
        from make_email_dataset import main as generate_datasets

        generate_datasets()


# --------------------------------------------------------------------------
# 2. SCORERS — candidate ScoreFns (texts -> bounded [0, 1] scores)
# --------------------------------------------------------------------------

class HashingEmbedder:
    """Tiny deterministic word-hashing embedder (demo stand-in for a real model)."""

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim))
        for i, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                vectors[i, zlib.crc32(token.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return vectors / norms


EMBEDDER = HashingEmbedder()


def make_embed_scorer(description: str) -> object:
    """Scorer factory: cosine similarity to the given task description."""
    desc_emb = EMBEDDER.encode([description])[0]

    def score_fn(emails: list[str]) -> np.ndarray:
        return from_cosine(EMBEDDER.encode(emails) @ desc_emb)

    return score_fn


# A naive hand-tuned heuristic: three keywords, hit fraction in [0, 1].
# It cannot see bills phrased with "statement", "charged", "receipt",
# "amount", or "due" — exactly the blindness compare_scorers() exposes.
BILL_KEYWORDS = ("invoice", "payment", "overdue")


def keyword_scorer(emails: list[str]) -> np.ndarray:
    """Fraction of bill-ish keywords present — a classic naive baseline."""
    scores = []
    for email in emails:
        tokens = set(re.findall(r"[a-z0-9]+", email.lower()))
        scores.append(sum(keyword in tokens for keyword in BILL_KEYWORDS)
                      / len(BILL_KEYWORDS))
    return np.asarray(scores, dtype=np.float64)


# --------------------------------------------------------------------------
# 3-6. THE WALKTHROUGH
# --------------------------------------------------------------------------

def main() -> None:
    ensure_datasets()
    records = load_dataset(CALIBRATION_PATH)  # cfar validates the schema
    n_bill = sum(1 for r in records if r.label == "bill")
    print(f"calibration dataset: {len(records)} labeled records "
          f"({n_bill} bill / {len(records) - n_bill} benign)")

    # --- 3. COMPARE: which scorer / prompt separates bills from benign? ---
    print("\n[1] comparing candidate scorers at a 5% false-alarm budget ...")
    candidates = {
        "embedding + detailed prompt": make_embed_scorer(DETAILED_PROMPT),
        "embedding + vague prompt": make_embed_scorer(VAGUE_PROMPT),
        "keyword overlap": keyword_scorer,
    }
    prompts = {
        "embedding + detailed prompt": DETAILED_PROMPT,
        "embedding + vague prompt": VAGUE_PROMPT,
    }
    comparison = compare_scorers_on_dataset(
        candidates,
        CALIBRATION_PATH,
        route=ROUTE,
        signal_label="bill",
        prompts=prompts,
        target_pfa=0.05,
    )
    print(comparison.summary())
    best_name = comparison.best.name
    best_scorer = candidates[best_name]
    best_prompt = prompts.get(best_name)

    # --- 4. CALIBRATE: winning scorer + dataset -> gamma + manifest -------
    print(f"\n[2] calibrating the winner ({best_name!r}) ...")
    evidence = calibrate_from_dataset(
        best_scorer,
        CALIBRATION_PATH,
        route=ROUTE,
        signal_label="bill",
        prompt=best_prompt,
        target_pfa=0.05,
    )
    print(evidence.summary())
    print(f"\ncalibrated with prompt: {evidence.manifest.routes[ROUTE].prompt!r}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = evidence.save_manifest(OUT_DIR / "manifest.json")
    evidence.export_report(OUT_DIR / "report.html")
    print(f"\nsaved {manifest_path} and {OUT_DIR / 'report.html'}")

    # --- 5. RUNTIME: gate the heldout split, score against its labels ------
    heldout = load_dataset(HELDOUT_PATH)
    gate = RuntimeGate.from_manifest(manifest_path)
    gamma = gate.manifest.routes[ROUTE].threshold
    print(f"\n[3] runtime gate on the heldout split (gamma = {gamma:.4f}):")
    correct = 0
    for record in heldout:
        score = float(best_scorer([record.case])[0])
        triggered = gate.evaluate({ROUTE: score})
        label = "BILL" if triggered else "benign"
        correct += label.lower() == record.label
        print(f"  {label:6s} score={score:.3f}  {record.case[:58]}")
    print(f"  heldout accuracy vs labels: {correct}/{len(heldout)}")

    # --- 6. DRIFT: has the live benign distribution moved? -----------------
    print("\n[4] drift monitoring on live benign traffic:")
    monitor = DriftMonitor.from_manifest(manifest_path)
    live_clean = [r.case for r in load_dataset(LIVE_PATH)]
    report = monitor.check(ROUTE, best_scorer(live_clean))
    print(f"  stationary live dataset:  drift={report.drift_detected} "
          f"(KS p = {report.ks_pvalue:.3f})")
    live_shifted = [r.case for r in load_dataset(DRIFT_PATH)]
    report = monitor.check(ROUTE, best_scorer(live_shifted))
    print(f"  shifted drift dataset:   drift={report.drift_detected} "
          f"(KS p = {report.ks_pvalue:.3g})")
    print("  -> recalibrate before trusting gamma on the shifted traffic")


if __name__ == "__main__":
    main()

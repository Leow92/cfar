"""Generate the email-bills demo datasets under examples/data/.

Schema: each file is a JSON array of records with exactly two fields::

    {"case": str, "label": str}

    case    the raw email text, exactly as the scorer sees it at runtime.
    label   ground truth: "bill" (the signal class) or "benign" (H0 traffic).

Workflow roles are expressed with separate files rather than an extra field:

    emails_bills.json          calibration — benign (ordinary + 20% near-miss
                               finance chatter) + bills; the data behind
                               compare_scorers_on_dataset() /
                               calibrate_from_dataset()
    emails_bills_heldout.json  hand-written bills and benign emails, untouched
                               by calibration; the runtime gate is scored
                               against these labels
    emails_bills_live.json     fresh stationary benign traffic; drift control
                               (DriftMonitor must stay quiet)
    emails_bills_drift.json    benign finance newsletters; same labels, but a
                               shifted score distribution (DriftMonitor must
                               flag it, prompting recalibration)

Deterministic: fixed seeds, no network. Regenerate with:

    python examples/make_email_dataset.py

Run directly, or let examples/email_bills.py invoke it on first run (the
JSON files are cached under examples/data/, which is gitignored like all
demo data in this repo).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

CALIBRATION_PATH = DATA_DIR / "emails_bills.json"
HELDOUT_PATH = DATA_DIR / "emails_bills_heldout.json"
LIVE_PATH = DATA_DIR / "emails_bills_live.json"
DRIFT_PATH = DATA_DIR / "emails_bills_drift.json"

# Ordinary personal / work email.
BENIGN_TEMPLATES = [
    "Hey {name}, can we move the standup to 10am? I have a dentist appointment.",
    "The quarterly report draft is in the shared drive, comments welcome.",
    "Thanks for lunch yesterday! We should do it again soon.",
    "Your weekly digest: five tips for better sleep and calmer mornings.",
    "Don't forget the team offsite next Thursday; bring comfortable shoes.",
    "I pushed the fix for the login bug, staging is green again.",
    "Happy birthday! Hope you have a great one.",
    "This week in tech: foldable phones, AI wearables, and robot vacuums.",
    "Can you review my pull request when you get a chance?",
    "The parking spot rotation changes next month, check the calendar.",
    "Mom called, she says hi and wants to plan the trip.",
    "New recipe idea: miso-glazed salmon with roasted broccoli.",
]

# Near-miss traffic: emails that *talk about* money, invoices, or payments
# without being bills. Every production classifier has to survive these —
# they are exactly why the cutoff must be calibrated, not guessed.
NEAR_MISS_TEMPLATES = [
    "The landlord said the rent payment goes out on the first.",
    "I attached the receipt from the team dinner for expense reporting.",
    "This week in personal finance: budgeting apps and savings rates.",
    "Your order #{id} has shipped and will arrive on Tuesday.",
    "Your flight to Berlin is confirmed for {date}, gate details to follow.",
    "The expense report is due to HR by Friday, please submit yours.",
    "Money talk: automating your finances and growing your savings.",
    "Can you approve the supplier invoice for the office plants?",
    "The invoice factoring article covers payment terms in detail.",
    "Please review the payment schedule and statement terms before Friday.",
    "The utility company sent the invoice copy for our records.",
    "Your hotel booking is confirmed for two nights in April.",
]

BILL_TEMPLATES = [
    "Your invoice #{id} for ${amount} is due on {date}. Pay online to avoid late fees.",
    "Payment reminder: your electricity bill of ${amount} is overdue.",
    "Your monthly internet statement is ready. Amount due: ${amount}.",
    "We've charged your card ${amount} for your subscription. Receipt attached; amount due annually.",
    "FINAL NOTICE: invoice #{id} (${amount}) is due by {date} or service stops.",
    "Your water utility bill for this period totals ${amount}, payment due within 14 days.",
    "Reminder: your credit card payment of ${amount} is due {date}.",
    "Your phone bill of ${amount} is now available. View your statement or pay the amount due.",
    "Unpaid invoice #{id}: settle ${amount} now; your account statement is attached.",
    "Your insurance premium of ${amount} is due for renewal on {date}.",
]

# Benign finance newsletters: money talk, still not bills. Used for the
# drift dataset — same labels, but a shifted score distribution.
DRIFT_TEMPLATES = [
    "Money tips: how to negotiate an invoice and automate bill payments.",
    "This week in personal finance: budgeting apps and savings rates.",
    "Newsletter: should you pay your mortgage early? A calculator inside.",
    "Your finance digest: spending review and payment habits to break.",
]

HELDOUT_EMAILS = [
    ("bill", "Your invoice #48122 for $129.90 is due on March 15; amount payable online."),
    ("bill", "Payment reminder: your gas bill of $84.20 is overdue."),
    ("bill", "Your monthly statement is ready. Amount due: $59.99."),
    ("benign", "Can you review my pull request when you get a chance?"),
    ("benign", "Thanks for lunch yesterday! We should do it again soon."),
    ("benign", "Can you pay me back for coffee? No rush at all."),
]

NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Casey", "Riley", "Morgan", "Avery"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def make_emails(templates: list[str], n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    emails: list[str] = []
    for _ in range(n):
        template = templates[int(rng.integers(len(templates)))]
        emails.append(template.format(
            name=NAMES[int(rng.integers(len(NAMES)))],
            id=int(rng.integers(10_000, 99_999)),
            amount=f"{rng.uniform(12.0, 480.0):.2f}",
            date=f"{MONTHS[int(rng.integers(len(MONTHS)))]} {int(rng.integers(1, 28))}",
        ))
    return emails


def benign_sample(n: int, seed: int) -> list[str]:
    """80% ordinary email + 20% near-miss finance chatter."""
    near_miss = make_emails(NEAR_MISS_TEMPLATES, n=n // 5, seed=seed)
    ordinary = make_emails(BENIGN_TEMPLATES, n=n - len(near_miss), seed=seed + 1)
    return near_miss + ordinary


def record(text: str, label: str) -> dict[str, str]:
    return {"case": text, "label": label}


def write_dataset(path: Path, records: list[dict[str, str]]) -> None:
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    counts: dict[str, int] = {}
    for r in records:
        counts[r["label"]] = counts.get(r["label"], 0) + 1
    summary = ", ".join(f"{n} {label}" for label, n in sorted(counts.items()))
    print(f"wrote {len(records):4d} records ({summary}) to {path.name}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # calibration: labeled benign (H0) and bill (H1) traffic
    calibration = [record(t, "benign") for t in benign_sample(n=500, seed=1)]
    calibration += [record(t, "bill") for t in make_emails(BILL_TEMPLATES, 200, seed=2)]
    write_dataset(CALIBRATION_PATH, calibration)

    # heldout: hand-written emails with ground-truth labels
    write_dataset(HELDOUT_PATH, [record(t, label) for label, t in HELDOUT_EMAILS])

    # live: fresh stationary benign traffic (drift control)
    write_dataset(LIVE_PATH, [record(t, "benign") for t in benign_sample(n=200, seed=99)])

    # drift: benign finance newsletters (shifted distribution)
    write_dataset(DRIFT_PATH, [record(t, "benign") for t in make_emails(DRIFT_TEMPLATES, 200, seed=100)])


if __name__ == "__main__":
    main()

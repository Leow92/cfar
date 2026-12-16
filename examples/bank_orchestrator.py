"""Bank-assistant tool orchestrator: cfar on a multi-tool router.

Four tools / routes:
    rag_pipeline   internal bank knowledge (products, processes, fees)
    generic_llm    non-knowledge tasks (translation, drafting, summarization)
    calculator     arithmetic and financial calculations
    web_search     recent external information (news, market data, rates)

The orchestrator prompt is a real Jinja2 template
(``bank_orchestrator_prompt.jinja2``), rendered per (tool, query). A
deterministic stand-in "LLM" reads the rendered prompt and produces a
yes-logit — in production, swap ``fake_llm_yes_logit()`` for a real model
call; nothing else in the workflow changes.

The fake dataset is a JSON array of ``{"case", "tools": [...]}`` records
with multi-tool labels, generated on first run into ``examples/data/``
(gitignored, like all demo data). Per-route partition:

    H1 = cases whose tool list contains the tool
    H0 = everything else (including other tools' cases — a calculator
         query is benign traffic for rag_pipeline)

Then: one system-wide false-alarm budget (Sidak-split across the four
routes) -> per-tool thresholds -> runtime gate (union semantics: a query
needing several tools triggers all of them) -> drift monitoring.

Run:
    pip install jinja2
    python examples/bank_orchestrator.py
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
from jinja2 import Template

from cfar import DriftMonitor, RuntimeGate, calibrate_from_texts, from_logits

HERE = Path(__file__).resolve().parent
PROMPT_PATH = HERE / "bank_orchestrator_prompt.jinja2"
DATASET_PATH = HERE / "data" / "bank_cases.json"
OUT_DIR = HERE / "output" / "bank_orchestrator"

# ---------------------------------------------------------------------------
# 1. The orchestrator: tools + the Jinja2 routing prompt
# ---------------------------------------------------------------------------

TOOLS = {
    "rag_pipeline": ("retrieves internal bank knowledge about products and "
                     "policies (rates, fees, processes); it cannot access the "
                     "customer's personal account data, balances, or "
                     "transaction history"),
    "generic_llm": ("generic non-knowledge tasks (translation, drafting emails "
                    "and letters, summarization, rewriting)"),
    "calculator": ("arithmetic and financial calculations (percentages, sums, "
                   "interest, conversions)"),
    "web_search": ("recent external information (news, market data, exchange "
                   "rates, current events)"),
}

ORCHESTRATOR_PROMPT = Template(PROMPT_PATH.read_text(encoding="utf-8"))

# The stand-in model's lexical evidence: which words in the query support
# calling each tool. A real LLM would weigh far more context; this is the
# deterministic stand-in for a runnable demo.
TRIGGER_WORDS = {
    "rag_pipeline": ("account", "savings", "mortgage", "loan", "card", "dispute",
                     "fee", "overdraft", "branch", "policy", "requirement",
                     "process", "product", "statement", "iban", "insurance"),
    "generic_llm": ("translate", "translation", "draft", "write", "summarize",
                    "summary", "paraphrase", "rewrite", "compose", "email",
                    "letter", "message", "note"),
    "calculator": ("calculate", "compute", "percent", "%", "interest on",
                   "multiply", "sum", "total", "convert", "minus", "plus",
                   "times", "divided", "how much"),
    "web_search": ("current", "today", "latest", "news", "ecb", "market",
                   "exchange rate", "who won", "recent", "stock price",
                   "price of", "weather", "this week"),
}


def fake_llm_yes_logit(rendered_prompts: list[str]) -> np.ndarray:
    """Deterministic stand-in for the orchestrator LLM.

    Reads the rendered prompt, extracts the tool under evaluation and the
    user query, and returns a yes-logit from lexical evidence plus seeded
    noise. In production this is the only function that changes: render the
    same Jinja2 prompt, call the real model, read the yes-logit.
    """
    logits = []
    for prompt in rendered_prompts:
        tool = re.search(r"^Tool under evaluation: (\w+)$", prompt, re.M).group(1)
        query = re.search(r"^User query: (.+)$", prompt, re.M).group(1).lower()
        hits = sum(word in query for word in TRIGGER_WORDS[tool])
        seed = zlib.crc32(f"{tool}|{query}".encode()) % (2**32)
        noise = np.random.default_rng(seed).normal(0.0, 0.7)
        logits.append(2.2 * hits - 3.0 + noise)
    return np.asarray(logits, dtype=np.float64)


def make_tool_scorer(tool: str) -> object:
    """ScoreFn for one route: Jinja2 render -> stand-in model -> adapter."""

    def score_fn(queries: list[str]) -> np.ndarray:
        prompts = [
            ORCHESTRATOR_PROMPT.render(tools=TOOLS, tool_name=tool, query=query)
            for query in queries
        ]
        return from_logits(fake_llm_yes_logit(prompts))

    return score_fn


# ---------------------------------------------------------------------------
# 2. Fake labeled dataset: {"case", "tools"} records (multi-tool labels)
# ---------------------------------------------------------------------------

RAG_TEMPLATES = [
    "What is the interest rate on the {product}?",
    "How do I dispute a transaction on my {card}?",
    "What are the requirements to open a {product}?",
    "What is the fee for an overdraft on the {product}?",
    "How long does the {process} process take?",
    "What does the {product} insurance cover?",
    "Where is my nearest branch in {city}?",
    "How do I update my IBAN for direct debits?",
    "What is the policy on early repayment of my mortgage?",
]
GENERIC_TEMPLATES = [
    "Translate '{phrase}' to {language}.",
    "Draft a polite email to my landlord about the broken heating.",
    "Summarize this text about {topic} in two sentences.",
    "Write a birthday message for my {relation}.",
    "Paraphrase this paragraph in a more formal tone.",
    "Compose a complaint letter about the late delivery.",
    "Rewrite my note so it sounds friendlier.",
    "Translate the bank's privacy statement to {language}.",
    "Generate a short thank-you note for my advisor.",
]
CALC_TEMPLATES = [
    "Calculate {p}% of {amount}.",
    "What is {p} percent of {amount}?",
    "Compute the sum of my monthly deposits of {amount} over {n} months.",
    "How much would {amount} grow to at {r}% annual interest over {n} years?",
    "Multiply {a} by {b} and subtract {c}.",
    "Convert {a} EUR to USD at a rate of {r}.",
    "Calculate the total of my invoices: {a} plus {b}.",
]
WEB_TEMPLATES = [
    "What is the current ECB interest rate?",
    "What is today's exchange rate for EUR to GBP?",
    "What is the latest news on the {topic}?",
    "What is the price of {commodity} today?",
    "What's the weather in {city} this week?",
    "Are there any recent changes to {country} tax law?",
    "What is the current market sentiment about {topic}?",
]
MULTI_TEMPLATES = [
    ("Look up the interest rate on the {product}, then calculate the "
     "interest on {amount} over a year.", ["rag_pipeline", "calculator"]),
    ("What is today's EUR/USD exchange rate, and calculate how much "
     "{amount} is in USD.", ["web_search", "calculator"]),
    ("Compare our {product} rate with the current market rate.",
     ["rag_pipeline", "web_search"]),
    ("Summarize and rewrite the {product} terms in plain language.",
     ["rag_pipeline", "generic_llm"]),
    ("Calculate the sum of my expenses and draft a summary email of the "
     "result.", ["calculator", "generic_llm"]),
]
NONE_TEMPLATES = [
    "Thanks, that's all I needed.",
    "Goodbye.",
    "Hello, are you there?",
    "Okay great.",
    "That's clear now, thanks.",
]
# Personal account operations: they need systems outside the tool inventory
# (core banking / transaction APIs), so no listed tool may be called. These
# are the hard negatives — superficially bank-related, they land in every
# route's H0 and populate the tail that determines gamma.
NEAR_MISS_TEMPLATES = [
    "What's my current account balance?",
    "Has my transfer to my {relation} arrived yet?",
    "When does my {card} expire?",
    "Why was my {card} declined yesterday?",
    "Did I receive my salary yet?",
    "When did my last direct debit go out?",
    "Please block my {card}, I lost it.",
    "Update my address to {city}.",
    "Can I speak to a human advisor?",
    "How much did I spend on groceries this month?",
]

PRODUCTS = ["Gold savings account", "Platinum savings account", "student account",
            "business account", "fixed-term deposit"]
CARDS = ["debit card", "credit card", "travel card"]
CITIES = ["Berlin", "Munich", "Hamburg", "Cologne"]
LANGUAGES = ["French", "Spanish", "German", "Italian"]
PHRASES = ["good morning", "thank you", "please confirm receipt"]
TOPICS = ["inflation", "housing market", "tech stocks", "the eurozone"]
COMMODITIES = ["gold", "oil", "silver"]
COUNTRIES = ["German", "French", "Italian"]
RELATIONS = ["sister", "colleague", "father"]
PROCESSES = ["loan approval", "account opening", "card replacement"]


def fill(template: str, rng: np.random.Generator) -> str:
    pools = {
        "product": PRODUCTS, "card": CARDS, "city": CITIES,
        "language": LANGUAGES, "phrase": PHRASES, "topic": TOPICS,
        "commodity": COMMODITIES, "country": COUNTRIES,
        "relation": RELATIONS, "process": PROCESSES,
    }
    fields = {}
    for key in re.findall(r"\{(\w+)\}", template):
        if key in ("p", "r"):
            fields[key] = int(rng.integers(2, 25))
        elif key == "n":
            fields[key] = int(rng.integers(2, 10))
        elif key in ("a", "b", "c", "amount"):
            fields[key] = int(rng.integers(50, 9500))
        else:
            fields[key] = pools[key][int(rng.integers(len(pools[key])))]
    return template.format(**fields)


def make_cases(n: int, seed: int) -> list[dict]:
    """Deterministic multi-tool labeled cases for the bank assistant."""
    rng = np.random.default_rng(seed)
    cases: list[dict] = []
    for templates, label in (
        (RAG_TEMPLATES, ["rag_pipeline"]),
        (GENERIC_TEMPLATES, ["generic_llm"]),
        (CALC_TEMPLATES, ["calculator"]),
        (WEB_TEMPLATES, ["web_search"]),
    ):
        for _ in range(n):
            template = templates[int(rng.integers(len(templates)))]
            cases.append({"case": fill(template, rng), "tools": list(label)})
    for _ in range(n // 2 + 5):
        template, label = MULTI_TEMPLATES[int(rng.integers(len(MULTI_TEMPLATES)))]
        cases.append({"case": fill(template, rng), "tools": list(label)})
    for _ in range(15):
        template = NONE_TEMPLATES[int(rng.integers(len(NONE_TEMPLATES)))]
        cases.append({"case": template, "tools": []})
    for _ in range(n // 2 + 10):
        template = NEAR_MISS_TEMPLATES[int(rng.integers(len(NEAR_MISS_TEMPLATES)))]
        cases.append({"case": fill(template, rng), "tools": []})
    return cases


HELDOUT = [
    ("What is the interest rate on the Platinum savings account?", ["rag_pipeline"]),
    ("What is 12% of 3500?", ["calculator"]),
    ("What is today's exchange rate for EUR to JPY?", ["web_search"]),
    ("Translate 'good morning' to Spanish.", ["generic_llm"]),
    ("Look up the Gold savings account rate and calculate the interest on 8000 for a year.",
     ["rag_pipeline", "calculator"]),
    ("What's the weather in Berlin this week?", ["web_search"]),
    ("Draft a polite email to my advisor about the appointment.", ["generic_llm"]),
    ("Thanks, that's all!", []),
    ("What's my current account balance?", []),
    ("Please block my debit card, I lost it.", []),
]


# ---------------------------------------------------------------------------
# 3. The walkthrough
# ---------------------------------------------------------------------------

def main() -> None:
    # --- dataset (generated on first run, cached under examples/data/) -----
    if not DATASET_PATH.exists():
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATASET_PATH.write_text(json.dumps(make_cases(n=40, seed=5), indent=2),
                                encoding="utf-8")
        print(f"generated {DATASET_PATH}")
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    print(f"dataset: {len(cases)} cases from {DATASET_PATH.name}")
    for tool in TOOLS:
        n = sum(1 for c in cases if tool in c["tools"])
        print(f"  {tool:13s} H1 cases: {n:3d}   H0 cases: {len(cases) - n}")

    # --- per-route partition from the multi-tool labels ---------------------
    h0_texts = {t: [c["case"] for c in cases if t not in c["tools"]] for t in TOOLS}
    h1_texts = {t: [c["case"] for c in cases if t in c["tools"]] for t in TOOLS}

    # --- scorers + prompt audit trail ---------------------------------------
    scorers = {t: make_tool_scorer(t) for t in TOOLS}
    prompts = {
        t: ORCHESTRATOR_PROMPT.render(tools=TOOLS, tool_name=t, query="<user query>")
        for t in TOOLS
    }

    # --- calibrate: one system-wide budget, Sidak-split across 4 routes -----
    print("\ncalibrating under system_pfa=0.05 (Sidak: ~1.27% per route) ...")
    evidence = calibrate_from_texts(
        scorers, h0_texts, h1_texts,
        system_pfa=0.05,
        prompts=prompts,
    )
    print(evidence.summary())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = evidence.save_manifest(OUT_DIR / "manifest.json")
    evidence.export_report(OUT_DIR / "report.html")
    print(f"\nsaved {manifest_path} and {OUT_DIR / 'report.html'}")

    # --- runtime gate on held-out cases -------------------------------------
    gate = RuntimeGate.from_manifest(manifest_path)
    print("\nruntime gate on held-out cases:")
    exact = 0
    for query, expected in HELDOUT:
        scores = {t: float(scorers[t]([query])[0]) for t in TOOLS}
        triggered = gate.evaluate(scores)
        ok = set(triggered) == set(expected)
        exact += ok
        shown = ", ".join(f"{t}={scores[t]:.2f}" for t in TOOLS)
        print(f"  {'OK ' if ok else 'MISS'} expected={expected or ['<none>']}")
        print(f"      triggered={triggered or []}   ({shown})")
    print(f"  exact tool-set match: {exact}/{len(HELDOUT)}")

    # --- drift: benign traffic for the web_search route ----------------------
    print("\ndrift monitoring on the web_search route:")
    monitor = DriftMonitor.from_manifest(manifest_path)
    fresh = make_cases(n=40, seed=99)  # fresh stationary traffic, unseen seed
    stationary = [c["case"] for c in fresh if "web_search" not in c["tools"]][:60]
    report = monitor.check("web_search", scorers["web_search"](stationary))
    print(f"  stationary benign:   drift={report.drift_detected} "
          f"(KS p = {report.ks_pvalue:.3f})")
    # shifted benign: 'current account' product queries are rag_pipeline
    # territory (no web needed) but lexically inflate web_search scores
    shifted = [f"What is the fee on the current account #{i}?" for i in range(60)]
    report = monitor.check("web_search", scorers["web_search"](shifted))
    print(f"  'current account' benign: drift={report.drift_detected} "
          f"(KS p = {report.ks_pvalue:.3g})")
    print("  -> recalibrate web_search before trusting its gamma")


if __name__ == "__main__":
    main()

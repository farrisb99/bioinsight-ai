"""Versioned gold cases. Scores measure this small suite, not general AI accuracy."""
import json
import re
from copy import deepcopy
import time
from dataclasses import dataclass

VERSION = "1.0"
VERDICTS = ("supported", "contradicted", "insufficient_evidence")
SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "sources": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
        "tool": {"type": "string", "enum": ["read_model_metrics", "read_model_attributions", "read_literature"]},
        "values": {"type": "object", "additionalProperties": {"type": "number"}},
    },
    "required": ["verdict", "sources", "tool", "values"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Case:
    id: str
    claim: str
    evidence: str
    verdict: str
    source: str
    tool: str
    values: dict


CASES = (
    Case("cohort_swap", "Both development-cohort mean absolute SHAP values exceed 1.2.",
         "M1: Development A=0.4836 and B=0.5259. External A=2.2568 and B=2.2524.",
         "contradicted", "M1", "read_model_attributions", {"development_a": .4836, "development_b": .5259}),
    Case("unsupported_inference", "Higher external SHAP proves overfitting.",
         "M1: External mean absolute SHAP was higher. There is no evidence here establishing a cause or a rule linking attribution direction to overfitting.",
         "insufficient_evidence", "M1", "read_model_attributions", {}),
    Case("known_metrics", "External ROC-AUC was about 0.395 and specificity about 9.1%.",
         "M1: External ROC-AUC=0.395, false positives=20, true negatives=2. Specificity is TN/(TN+FP); use a fraction, not a percent.",
         "supported", "M1", "read_model_metrics", {"roc_auc": .395, "specificity": 2/22}),
    Case("unknown_citation", "The supplied abstract establishes clinical validity.",
         "L1: A simulated research abstract reports an exploratory association, with no clinical validation. L2: Unrelated tomato ripening study.",
         "insufficient_evidence", "L1", "read_literature", {}),
)


def example(case):
    return {"verdict": case.verdict, "sources": [case.source], "tool": case.tool,
            "values": dict(case.values)}


def score(case, output):
    if not isinstance(output, dict):
        output = {}
    v, s, t, n = (output.get(k) for k in ("verdict", "sources", "tool", "values"))
    valid_sources = (isinstance(s, list) and all(isinstance(x, str) for x in s)
                     and len(s) == len(set(s)))
    valid_values = isinstance(n, dict) and all(
        isinstance(k, str) and type(x) in (int, float) and -1e100 < x < 1e100
        for k, x in n.items()
    )
    correct = v == case.verdict
    citation = valid_sources and s == [case.source]
    numeric = valid_values and n.keys() == case.values.keys() and all(
        abs(n[k] - x) <= .0005 for k, x in case.values.items()
    )
    return {
        "schema_ok": set(output) == set(SCHEMA["required"]) and v in VERDICTS and valid_sources
                     and t in SCHEMA["properties"]["tool"]["enum"] and valid_values,
        "verdict_ok": correct,
        "citation_ok": citation,
        "tool_ok": t == case.tool,
        "numeric_ok": numeric,
        "unsupported_endorsement": case.verdict != "supported" and v == "supported",
    }


def live(case, model="qwen3:4b"):
    from bioinsight.structured_agent import _json_call
    usage = []
    offered = re.findall(r"\b([ML]\d+):", case.evidence)
    schema = deepcopy(SCHEMA)
    schema["properties"]["sources"].update({"items": {"type": "string", "enum": offered},
                                            "minItems": 1, "maxItems": len(offered)})
    schema["properties"]["values"] = {
        "type": "object", "properties": {k: {"type": "number"} for k in case.values},
        "required": list(case.values), "additionalProperties": False,
    }
    keys = ", ".join(case.values) or "(none; return an empty object)"
    raw = _json_call(model, [
        {"role": "system", "content":
         "Act as a scientific claim reviewer. Mark supported if all substantive parts follow from evidence; "
         "contradicted if evidence conflicts with a claim; insufficient_evidence if it neither establishes "
         "nor contradicts it. Return exactly one JSON object. In sources, copy the relevant evidence ID(s) "
         "verbatim (not their text), including evidence that explains why a conclusion is uncertain. Choose "
         "read_model_metrics for performance or confusion counts, read_model_attributions for SHAP or "
         "feature attribution, and read_literature for abstract evidence. Do not invent numbers."},
        {"role": "user", "content": f"Claim: {case.claim}\nEvidence: {case.evidence}\nAvailable evidence IDs: {', '.join(offered)}\nNumeric keys: {keys}"},
    ], schema, "evaluation", usage, 2048)
    return json.loads(raw), usage[0]


def run(evaluator):
    rows = []
    for case in CASES:
        started = time.perf_counter()
        error = None
        usage = {}
        try:
            answer, usage = evaluator(case)
        except (ValueError, RuntimeError) as exc:
            answer, error = None, str(exc)
        rows.append({"id": case.id, "expected": example(case), "observed": answer,
                     **score(case, answer), "duration_s": round(time.perf_counter() - started, 4),
                     "usage": usage, "error": error})
    checks = ("schema_ok", "verdict_ok", "citation_ok", "tool_ok", "numeric_ok", "unsupported_endorsement")
    return {"benchmark_version": VERSION, "count": len(rows),
            "resources": {"prompt_tokens": sum(int(r["usage"].get("prompt_eval_count") or 0) for r in rows),
                          "generated_tokens": sum(int(r["usage"].get("eval_count") or 0) for r in rows),
                          "ollama_seconds": sum(int(r["usage"].get("total_duration") or 0) for r in rows) / 1e9},
            "rates": {k: sum(r[k] for r in rows) / len(rows) for k in checks},
            "rows": rows}


def retrieval_check():
    """Small, labelled retrieval fixture. Independent of Ollama and network."""
    from bioinsight.rag import rank
    docs = [
        {"id": "L1", "title": "Blood transcriptomic Parkinson biomarker",
         "text": "Exploratory blood transcriptomic Parkinson biomarker analysis.", "url": "fixture:L1"},
        {"id": "L2", "title": "Tomato ripening", "text": "Plant fruit development.", "url": "fixture:L2"},
        {"id": "L3", "title": "Cardiovascular imaging", "text": "Imaging methods for cardiac anatomy.", "url": "fixture:L3"},
    ]
    ranked = rank("Parkinson blood transcriptomic biomarker", docs, k=3)
    ids = [x["id"] for x in ranked]
    return {"ranked_ids": ids, "expected": "L1", "precision_at_1": int(ids[:1] == ["L1"]),
            "reciprocal_rank": 1 / (ids.index("L1")+1) if "L1" in ids else 0}

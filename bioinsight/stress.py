"""Repeatable, isolated release stress checks. No live service calls."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from bioinsight import evaluation, knowledge, tracking

COUNT = 32
WORKERS = 8


def run():
    started = perf_counter()
    case = evaluation.CASES[0]
    malformed = [None, [], {}, {"sources": [{}]}, {"sources": [["D1"]]}, {"verdict": None},
                 {"values": {"development_a": 10**1000, "development_b": float("nan")}},
                 {"values": {"development_a": 10**1000, "development_b": 0.5259}},
                 {"values": {"development_a": False}}, {"sources": ["M1", "M1"]}]
    for value in malformed * 100:
        assert not evaluation.score(case, value)["schema_ok"]
    with TemporaryDirectory(prefix="bioinsight-stress-") as d:
        root = Path(d)
        db = root / "knowledge.sqlite3"
        docs = [
            {"url": f"https://europepmc.org/article/fixture/{index}", "year": "1900",
             "title": f"Synthetic retrieval test {index}",
             "text": ("Parkinson blood transcriptomic biomarker" if index == 249
                      else f"Unrelated synthetic controls for leaf imaging {index}")}
            for index in range(250)
        ]
        assert knowledge.save_documents(docs, "synthetic stress fixture", db) == 250
        assert knowledge.save_documents(docs, "synthetic stress fixture", db) == 0
        store = root / "tracking"
        tracking.client(store)

        def exercise(number):
            found = knowledge.search("Parkinson blood transcriptomic biomarker", mode="lexical", path=db)
            assert len(found) == 1 and found[0]["url"].endswith("/249")
            return tracking.log("stress fixture", {"sequence": number}, {"fixture": "synthetic"}, store)

        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            runs = list(pool.map(exercise, range(COUNT)))
        assert len(set(runs)) == COUNT
        saved = tracking.history(store)
        assert {r["run_id"] for r in saved if r["status"] == "FINISHED"} == set(runs)
        assert {int(r["metrics"]["sequence"]) for r in saved} == set(range(COUNT))
    return {"malformed_outputs_rejected": 100 * len(malformed), "synthetic_abstracts": 250,
            "concurrent_workers": WORKERS, "retrievals": COUNT, "mlflow_runs_persisted": COUNT,
            "seconds": round(perf_counter()-started, 2)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

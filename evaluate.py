import json
import time
from assistant import Assistant

cases = [
    ("How do retries and dead letters work?", "jobs.md"),
    ("When does held stock expire?", "inventory.md"),
    ("How does BM25 combine with vectors?", "search.md"),
    ("How do I run the unit tests?", "development.md"),
]

app = Assistant()
recall = reciprocal = citations = 0
elapsed = []
for query, expected in cases:
    start = time.perf_counter()
    sources = [name for name, _ in app.retrieve(query)]
    result = app.answer(query)
    elapsed.append((time.perf_counter() - start) * 1000)
    citations += expected in result["sources"]
    recall += expected in sources
    reciprocal += 1 / (sources.index(expected) + 1) if expected in sources else 0
print(json.dumps({"queries": len(cases), "recall_at_3": recall / len(cases),
                  "mrr_at_3": reciprocal / len(cases),
                  "expected_source_in_citations": citations / len(cases),
                  "mean_ms": round(sum(elapsed) / len(elapsed), 2)}, indent=2))

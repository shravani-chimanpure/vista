"""Evaluation: retrieval metrics, evidence traceability, unsupported-claim and abstention checks."""
import json
from . import config
from .audit import unsupported_claims
from .normalize import normalize_file
from .pipeline import Diagnostician


def retrieval_metrics(dx, queries, ks=(1, 3, 5)):
    ranks, unapproved_in_top5 = [], 0
    for q in queries:
        hits = dx.retriever.search(q["query"], k=10)
        docs = [h.chunk.doc_id for h in hits]
        ranks.append(docs.index(q["expected_doc"]) + 1 if q["expected_doc"] in docs else None)
        unapproved_in_top5 += sum(1 for h in hits[:5] if not h.chunk.approved)
    n = len(queries)
    m = {f"recall@{k}": sum(1 for r in ranks if r and r <= k) / n for k in ks}
    m["mrr"] = sum(1 / r for r in ranks if r) / n
    m["unapproved_chunks_in_top5_per_query"] = unapproved_in_top5 / n
    m["n_queries"] = n
    return m


def end_to_end(dx, payload):
    reports = dx.diagnose_payload(payload)
    answered = [r for r in reports if r["status"] == "answered"]
    claims = [i for r in answered for k in ("causes", "checks", "actions") for i in r[k]]
    unsupported = sum(len(unsupported_claims(r, dx.store)) for r in answered)
    cited_unapproved = sum(1 for r in answered for s in r["sources"] if not dx.store[s["chunk_id"]].approved)
    return {"n_defects": len(reports), "answered": len(answered),
            "abstained": len(reports) - len(answered),
            "abstain_reasons": [r["abstain_reason"] for r in reports if r["status"] == "abstained"],
            "total_claims": len(claims), "unsupported_claims": unsupported,
            "claims_with_citation_rate": (sum(1 for c in claims if c.get("chunk_id")) / len(claims)) if claims else 1.0,
            "unapproved_sources_cited": cited_unapproved}


def run(dx=None):
    dx = dx or Diagnostician(audit_path=None)
    queries = json.loads(config.EVAL_FILE.read_text())
    payload = json.loads(config.SAMPLE_FILE.read_text())
    result = {"retrieval": retrieval_metrics(dx, queries), "end_to_end": end_to_end(dx, payload)}
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (config.OUT_DIR / "eval_report.json").write_text(json.dumps(result, indent=2))
    return result

from . import config
from .audit import unsupported_claims, write_audit
from .ingest import corpus_hash, load_corpus
from .normalize import class_query, normalize_file
from .report import build_report
from .retrieval import HybridRetriever
from .validate import precheck, validate


class Diagnostician:
    def __init__(self, docs_dir=config.DOCS_DIR, audit_path=config.AUDIT_FILE):
        self.chunks = load_corpus(docs_dir)
        self.store = {c.chunk_id: c for c in self.chunks}
        self.retriever = HybridRetriever(self.chunks)
        self.corpus_version = corpus_hash(docs_dir)
        self.audit_path = audit_path

    def diagnose(self, record):
        hits, verdicts = [], []
        abstain = precheck(record)
        if abstain:
            report = build_report(record, [], False, abstain)
        else:
            hits = self.retriever.search(class_query(record.defect_class))
            accepted, verdicts, ok, reason = validate(record, hits)
            report = build_report(record, accepted, ok, reason)
        bad = unsupported_claims(report, self.store)
        unsupported_count = len(bad)
        if bad:                                   # hard guard: never emit ungrounded claims
            report = build_report(record, [], False, "grounding check failed")
        if self.audit_path:
            write_audit(self.audit_path, {
                "corpus_version": self.corpus_version, "defect": record.to_dict(),
                "retrieved": [{"chunk_id": h.chunk.chunk_id, "rank": h.rank, "bm25": round(h.bm25, 3),
                               "dense": round(h.dense, 3), "rrf": round(h.rrf, 5)} for h in hits],
                "validation": [v.__dict__ for v in verdicts],
                "status": report["status"], "abstain_reason": report["abstain_reason"],
                "cited_chunks": [s["chunk_id"] for s in report["sources"]],
                "unsupported_claims": unsupported_count})
        return report

    def diagnose_payload(self, payload):
        return [self.diagnose(r) for r in normalize_file(payload)]

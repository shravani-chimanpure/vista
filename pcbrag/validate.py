"""Evidence validation: source approval, relevance, and evidence sufficiency."""
from .config import MIN_DENSE, MIN_DETECTION_CONF
from .schemas import Verdict


def validate(record, hits):
    verdicts, accepted = [], []
    for h in hits:
        c, reasons = h.chunk, []
        if not c.approved:
            reasons.append("source not approved")
        if record.defect_class not in c.defect_classes:
            reasons.append("document does not cover this defect class")
        if not (h.bm25 > 0 or h.dense >= MIN_DENSE):
            reasons.append("weak retrieval signal")
        ok = not reasons
        verdicts.append(Verdict(c.chunk_id, ok, reasons or ["accepted"]))
        if ok:
            accepted.append(h)
    sections = {h.chunk.section for h in accepted}
    if not accepted:
        return accepted, verdicts, False, "no approved, relevant evidence retrieved"
    if "causes" not in sections:
        return accepted, verdicts, False, "no approved evidence on possible causes"
    if not sections & {"checks", "actions"}:
        return accepted, verdicts, False, "no approved evidence on checks or corrective actions"
    return accepted, verdicts, True, "sufficient"


def precheck(record):
    """Return an abstain reason before retrieval, or None."""
    if record.status != "ok":
        return f"{record.status}: {record.note}"
    if record.confidence < MIN_DETECTION_CONF:
        return f"detector confidence {record.confidence:.2f} below threshold {MIN_DETECTION_CONF}"
    return None

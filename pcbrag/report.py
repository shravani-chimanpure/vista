"""Grounded report: every statement is copied verbatim from an approved chunk and cited."""
from .config import MAX_ITEMS


def build_report(record, accepted, sufficient, reason):
    rep = {"defect": record.to_dict(), "status": "answered" if sufficient else "abstained",
           "abstain_reason": None if sufficient else reason,
           "causes": [], "checks": [], "actions": [], "sources": []}
    if not sufficient:
        return rep
    seen, used = set(), {}
    for h in accepted:                       # accepted is already in rank order
        key = h.chunk.section if h.chunk.section in ("causes", "checks", "actions") else None
        if key is None:
            continue
        for item in h.chunk.items:
            if item in seen or len(rep[key]) >= MAX_ITEMS:
                continue
            seen.add(item)
            rep[key].append({"text": item, "chunk_id": h.chunk.chunk_id})
            used[h.chunk.chunk_id] = h.chunk
    rep["sources"] = [{"chunk_id": cid, "doc_id": c.doc_id, "title": c.title,
                       "reviewed_by": c.reviewed_by, "source": c.source}
                      for cid, c in used.items()]
    return rep


def render_markdown(rep):
    d = rep["defect"]
    lines = [f"### {d['defect_id']} - {d['class_label'] or d['raw_class']} (confidence {d['confidence']:.2f})"]
    if d.get("bbox") is not None:
        lines.append(f"**Bounding box:** {d['bbox']}")
    if rep["status"] == "abstained":
        lines.append(f"**No diagnosis issued.** Reason: {rep['abstain_reason']}. Route to a human reviewer.")
        return "\n".join(lines)
    for key, title in (("causes", "Possible causes"), ("checks", "Checks"), ("actions", "Corrective actions")):
        if rep[key]:
            lines.append(f"**{title}**")
            lines += [f"- {x['text']} [{x['chunk_id']}]" for x in rep[key]]
    lines.append("**Sources**")
    lines += [f"- {s['chunk_id']}: {s['title']} (reviewed by {s['reviewed_by']})" for s in rep["sources"]]
    return "\n".join(lines)

import json
import shutil
from pcbrag import config
from pcbrag.normalize import normalize
from pcbrag.pipeline import Diagnostician
from pcbrag.evaluate import retrieval_metrics, end_to_end


def dx():
    return Diagnostician(audit_path=None)


def rec(cls, conf):
    return normalize("img", {"class": cls, "confidence": conf, "bbox": [1, 2, 3, 4]}, 1)


def test_normalization_aliases_and_errors():
    assert rec("MB", 0.9).defect_class == "mouse_bite"
    assert rec("Mouse Bite", 0.9).defect_class == "mouse_bite"
    assert rec("scratch", 0.9).defect_class == "conductor_scratch"
    assert rec("solder_ball", 0.9).status == "unknown_class"
    assert rec("MB", "high").status == "invalid"
    assert rec("MB", 1.7).status == "invalid"


def test_answer_has_citations_and_no_unapproved_sources():
    r = dx().diagnose(rec("MB", 0.9))
    assert r["status"] == "answered"
    assert r["causes"] and (r["checks"] or r["actions"])
    assert all(x["chunk_id"] for k in ("causes", "checks", "actions") for x in r[k])
    assert all("DRAFT" not in s["doc_id"] for s in r["sources"])


def test_bbox_validation():
    assert rec("MB", 0.9).status == "ok"
    assert normalize("img", {"class": "MB", "confidence": 0.9, "bbox": [1, 2, 3]}, 1).status == "invalid"
    assert normalize("img", {"class": "MB", "confidence": 0.9, "bbox": [3, 2, 1, 4]}, 1).status == "invalid"
    assert normalize("img", {"class": "MB", "confidence": 0.9, "bbox": [1, "x", 3, 4]}, 1).status == "invalid"


def test_low_confidence_and_unknown_abstain():
    d = dx()
    assert d.diagnose(rec("OP", 0.2))["status"] == "abstained"
    assert d.diagnose(rec("solder_ball", 0.95))["status"] == "abstained"


def test_insufficient_evidence_abstains(tmp_path):
    for p in config.DOCS_DIR.glob("*.md"):
        text = p.read_text()
        if "DOC-SH-001" in text:   # strip checks+actions from the short-circuit doc
            text = text.split("## Recommended checks")[0]
        shutil.copy(p, tmp_path / p.name) if "DOC-SH-001" not in p.read_text() else (tmp_path / p.name).write_text(text)
    r = Diagnostician(docs_dir=tmp_path, audit_path=None).diagnose(rec("SH", 0.9))
    assert r["status"] == "abstained" and "checks or corrective" in r["abstain_reason"]


def test_draft_doc_is_rejected_in_validation():
    d = dx()
    hits = d.retriever.search("mouse bite notch cause", k=10)
    from pcbrag.validate import validate
    _, verdicts, _, _ = validate(rec("MB", 0.9), hits)
    drafts = [v for v in verdicts if "DRAFT" in v.chunk_id]
    assert all(not v.accepted for v in drafts)


def test_retrieval_quality_and_grounding():
    d = dx()
    m = retrieval_metrics(d, json.loads(config.EVAL_FILE.read_text()))
    assert m["recall@3"] >= 0.8
    e = end_to_end(d, json.loads(config.SAMPLE_FILE.read_text()))
    assert e["unsupported_claims"] == 0 and e["unapproved_sources_cited"] == 0

# PCB Defect Diagnostic RAG

**Web app:** upload photos -> YOLO (ONNX) detects defects -> RAG returns cited troubleshooting. See `DEPLOY.md` for training and Render deployment.

Grounded diagnostic reports for PCB defects detected by an **external** YOLO model. The project
consumes detector output (class + confidence + bbox), retrieves evidence from reviewed technical
documents, validates it, and produces a cited report **or abstains**.

```
detector JSON -> normalize -> hybrid retrieval -> evidence validation -> grounded report
                                                          \-> audit log + evaluation
```

## Dataset / taxonomy
DsPCBSD+ (figshare) defines 9 defect classes: Short (SH), Spur (SP), Spurious copper (SC), Open (OP),
Mouse bite (MB), Hole breakage (HB), Conductor scratch (CS), Conductor foreign object (CFO),
Base material foreign object (BMFO). Mapping and aliases live in `pcbrag/normalize.py`; check them
against your YOLO label file. The dataset provides images/labels only, not diagnostic knowledge, so the
knowledge base is a separate document corpus.

## Documents (important)
`data/docs/` contains one reviewed summary per defect class, written in original wording with
pointers to IPC-A-600 (acceptability) and IPC-9121 (process troubleshooting). IPC standards are
licensed and are not reproduced here. **Replace/extend these with your organisation's approved
documents** (same front matter: `doc_id, title, source, approved, reviewed_by, defect_classes`
and `## Description / Possible causes / Recommended checks / Corrective actions` sections).
`DRAFT-MB.md` is deliberately unapproved, to prove validation blocks it.

## Components
| Stage | File | Behaviour |
|---|---|---|
| Normalization | `normalize.py` | aliases -> canonical class; flags `unknown_class` / `invalid` |
| Ingestion | `ingest.py` | front-matter parsing, section chunks, corpus hash |
| Hybrid retrieval | `retrieval.py` | BM25 + LSA semantic, fused by reciprocal rank fusion |
| Validation | `validate.py` | approved source, class relevance, retrieval signal, sufficiency (causes + checks/actions) |
| Report | `report.py` | statements copied verbatim from approved chunks, each cited |
| Audit/eval | `audit.py`, `evaluate.py` | JSONL trail, Recall@k, MRR, unsupported-claim check |

Abstains when: confidence < 0.40 (`config.py`), unknown/invalid class, or insufficient approved evidence.

## Run
From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pcbrag.cli diagnose
python -m pcbrag.cli evaluate
python -m pytest -q
```

The default diagnosis reads `data/samples/detections.json` and writes:

- `outputs/report.md` — human-readable grounded report
- `outputs/report.json` — structured report
- `outputs/audit_log.jsonl` — retrieval/validation/audit trail
- `outputs/eval_report.json` — retrieval and end-to-end evaluation

For editable installation:

```bash
python -m pip install -e ".[test]"
pcbrag diagnose
pcbrag evaluate
pytest -q
```

Custom detector output can be supplied with:

```bash
python -m pcbrag.cli diagnose --input path/to/detections.json --out outputs/custom_report.md
```
Input format: `{"image_id": "...", "detections": [{"class": "MB", "confidence": 0.91, "bbox": [x1,y1,x2,y2]}]}`

## Limits / next steps
- Semantic backend is LSA (no model download). Replace `DenseLSA` with a sentence-embedding model
  by keeping the `scores(query)` interface.
- Eval queries (18) are small and synthetic; extend them with real engineer questions.
- Report text is extractive (no LLM), which makes unsupported claims structurally impossible; add an
  LLM writer later only behind the same verbatim-citation check.

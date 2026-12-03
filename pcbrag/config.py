from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
EVAL_FILE = ROOT / "data" / "eval" / "queries.json"
SAMPLE_FILE = ROOT / "data" / "samples" / "detections.json"
OUT_DIR = ROOT / "outputs"
AUDIT_FILE = OUT_DIR / "audit_log.jsonl"

MIN_DETECTION_CONF = 0.40   # below this the detector output is not trusted -> abstain
TOP_K = 8                   # chunks retrieved per defect
RRF_K = 60                  # reciprocal-rank-fusion constant
MIN_DENSE = 0.05            # minimum semantic similarity to count as a relevance signal
MAX_ITEMS = 4               # max bullets per report section

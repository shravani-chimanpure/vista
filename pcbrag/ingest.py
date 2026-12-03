"""Load reviewed markdown documents (with front matter) and split into section chunks."""
import hashlib
import re
from pathlib import Path
from .schemas import Chunk

SECTIONS = {"description": "description", "possible causes": "causes",
            "recommended checks": "checks", "corrective actions": "actions"}


def _parse_front_matter(text):
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        raise ValueError("document is missing front matter")
    meta = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        if v.startswith("["):
            v = [x.strip() for x in v.strip("[]").split(",") if x.strip()]
        elif v.lower() in ("true", "false"):
            v = v.lower() == "true"
        meta[k.strip()] = v
    return meta, m.group(2)


def load_corpus(docs_dir: Path) -> list:
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        parts = re.split(r"^## +", body, flags=re.M)[1:]
        for part in parts:
            head, _, content = part.partition("\n")
            section = SECTIONS.get(head.strip().lower())
            if section is None:
                continue
            lines = [l.strip() for l in content.splitlines() if l.strip()]
            items = [l[1:].strip() if l.startswith("-") else l for l in lines]
            if not items:
                continue
            chunks.append(Chunk(
                chunk_id=f"{meta['doc_id']}#{section}", doc_id=meta["doc_id"],
                title=meta.get("title", ""), section=section, items=items,
                defect_classes=meta.get("defect_classes", []),
                approved=bool(meta.get("approved", False)),
                reviewed_by=meta.get("reviewed_by", ""), source=meta.get("source", "")))
    return chunks


def corpus_hash(docs_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(docs_dir).glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]

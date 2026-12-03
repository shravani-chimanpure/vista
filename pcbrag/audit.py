import json
from datetime import datetime, timezone


def write_audit(path, entry):
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def unsupported_claims(report, chunk_store):
    """Return claims whose text is not found verbatim in an approved cited chunk."""
    bad = []
    for key in ("causes", "checks", "actions"):
        for item in report.get(key, []):
            c = chunk_store.get(item["chunk_id"])
            if c is None or not c.approved or item["text"] not in c.items:
                bad.append(item)
    return bad

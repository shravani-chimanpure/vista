import argparse
import json
from pathlib import Path
from . import config
from .evaluate import run as run_eval
from .pipeline import Diagnostician
from .report import render_markdown


def main():
    ap = argparse.ArgumentParser(prog="pcbrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose", help="diagnose detector output (JSON)")
    d.add_argument("--input", default=str(config.SAMPLE_FILE))
    d.add_argument("--out", default=str(config.OUT_DIR / "report.md"))
    sub.add_parser("evaluate", help="retrieval and grounding evaluation")
    args = ap.parse_args()

    if args.cmd == "diagnose":
        dx = Diagnostician()
        payload = json.loads(Path(args.input).read_text())
        reports = dx.diagnose_payload(payload)
        md = f"# Diagnostic report - {payload.get('image_id')}\n\n" + "\n\n".join(render_markdown(r) for r in reports)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(reports, indent=2))
        print(md)
        print(f"\nAudit trail: {config.AUDIT_FILE}")
    else:
        print(json.dumps(run_eval(), indent=2))


if __name__ == "__main__":
    main()

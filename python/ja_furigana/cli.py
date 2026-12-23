"""Command-line interface for `ja-furigana` ONNX inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ja_furigana.onnx_inference import DEFAULT_REPO_ID, FuriganaAnnotator


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ja-furigana",
        description="Context-aware Japanese furigana annotation via local ONNX Runtime.",
    )
    parser.add_argument("text", nargs="*", help="Japanese text to annotate (or read from stdin)")
    parser.add_argument("--file", type=Path, default=None, help="Read UTF-8 input text from file")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face model repo ID")
    parser.add_argument(
        "--variant",
        choices=("small-6l", "base-12l"),
        default="base-12l",
        help="Model tier (default: base-12l)",
    )
    parser.add_argument(
        "--precision",
        choices=("int8", "fp16"),
        default="int8",
        help="ONNX precision (default: int8)",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Load model from local directory instead of Hugging Face Hub",
    )
    parser.add_argument("--lexicon", type=Path, default=None, help="Local lexicon .tsv.gz path")
    parser.add_argument("--splits", type=Path, default=None, help="Local furigana_splits .tsv.gz")
    parser.add_argument(
        "--numeral-mode",
        choices=("all", "counters", "jukujikun_only"),
        default="all",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--html", action="store_true", help="Output HTML <ruby> markup")
    parser.add_argument("--json", action="store_true", help="Output structured JSON")
    args = parser.parse_args(argv)

    if args.file is not None:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = " ".join(args.text)
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.error("Provide Japanese text as an argument, --file, or via stdin.")

    if args.local_dir is not None:
        if args.lexicon is None or args.splits is None:
            parser.error("--lexicon and --splits are required with --local-dir")
        annotator = FuriganaAnnotator.from_local_dir(
            args.local_dir,
            args.lexicon,
            args.splits,
            precision=args.precision,
            num_threads=args.threads,
            numeral_mode=args.numeral_mode,
        )
    else:
        annotator = FuriganaAnnotator.from_pretrained(
            args.repo_id,
            variant=args.variant,
            precision=args.precision,
            num_threads=args.threads,
            numeral_mode=args.numeral_mode,
        )

    rec = annotator.annotate(text)
    if args.json:
        payload = {
            "text": rec.text,
            "runs": [
                {
                    "start": r.start,
                    "end": r.end,
                    "surface": r.surface,
                    "reading": r.reading,
                    "units": r.units,
                    "confidence": r.confidence,
                    "alternatives": r.alternatives,
                }
                for r in rec.runs
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.html:
        print(rec.format_html_ruby())
    else:
        print(rec.format_bracketed())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

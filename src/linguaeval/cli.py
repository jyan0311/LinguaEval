"""CLI: ``linguaeval score-jsonl`` / ``linguaeval suites`` / ``linguaeval score-one``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_suites(_: argparse.Namespace) -> int:
    from linguaeval.protocols import SUITES

    for sid, spec in SUITES.items():
        print(f"## {sid}")
        print(json.dumps(spec.to_dict(), indent=2, ensure_ascii=False))
        print()
    return 0


def _cmd_score_one(args: argparse.Namespace) -> int:
    from linguaeval.lid import LanguageID
    from linguaeval.math_score import score_math
    from linguaeval.metrics import score_record

    lid = LanguageID(args.lid_path)
    if args.pred_file:
        pred = Path(args.pred_file).read_text(encoding="utf-8")
    else:
        pred = args.pred or ""
    row = {
        "prediction": pred,
        "gold_answer": args.gold,
        "lang": args.lang,
        "target_answer_lang": args.lang,
    }
    scored = score_record(row, lid=lid, math_backend=args.math_backend)
    print(json.dumps({k: scored[k] for k in (
        "acc", "etr", "tar", "format_ok", "joint", "consistency", "joint_psa",
        "think_lid", "answer_lid", "full_lid", "math_backend", "score_version",
    )}, indent=2))
    # also show raw math score
    print("math_score=", score_math(args.gold, pred, backend=args.math_backend))
    return 0


def _cmd_score_jsonl(args: argparse.Namespace) -> int:
    from linguaeval.io_utils import read_jsonl, write_json, write_jsonl
    from linguaeval.lid import LanguageID
    from linguaeval.metrics import aggregate_reports, score_record
    from linguaeval.protocols import get_suite

    suite = get_suite(args.suite) if args.suite else None
    math_backend = args.math_backend or (suite.math_backend if suite else "auto")
    lid = LanguageID(args.lid_path)

    rows = read_jsonl(args.input)
    scored = [
        score_record(
            r,
            lid=lid,
            math_backend=math_backend,
            thinking_lang=args.thinking_lang,
            answer_lang_field=args.answer_lang_field,
        )
        for r in rows
    ]
    report = aggregate_reports(scored, lang_field=args.lang_field)
    report["suite_id"] = args.suite
    report["math_backend"] = math_backend
    report["lid_path"] = str(lid.model_path)
    report["input"] = str(Path(args.input).resolve())
    report["n"] = len(scored)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or Path(args.input).stem
    write_jsonl(out_dir / f"{stem}.scored.jsonl", scored)
    write_json(out_dir / f"{stem}.report.json", report)

    m = report["micro"]
    print(
        f"[linguaeval] n={m['n']} acc={m['acc']:.4f} etr={m['etr']:.4f} "
        f"tar={m['tar']:.4f} joint={m['joint']:.4f} consistency={m['consistency']:.4f} "
        f"joint_psa={m['joint_psa']:.4f}"
    )
    print(f"wrote {out_dir / f'{stem}.report.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="linguaeval",
        description="LinguaEval: Math-Verify Acc + fastText LID for multilingual LLM eval",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("suites", help="Print frozen suite specs (R2-PSA-A / R2-S1 / R2-T1)")
    s.set_defaults(func=_cmd_suites)

    o = sub.add_parser("score-one", help="Score a single prediction")
    o.add_argument("--gold", required=True)
    o.add_argument("--pred", default="")
    o.add_argument("--pred-file", default=None)
    o.add_argument("--lang", default="en", help="Target answer language")
    o.add_argument("--lid-path", default=None)
    o.add_argument("--math-backend", default="auto", choices=["auto", "math_verify", "lighteval"])
    o.set_defaults(func=_cmd_score_one)

    j = sub.add_parser("score-jsonl", help="Score a JSONL of generations and write report")
    j.add_argument("--input", "-i", required=True, help="Input predictions JSONL")
    j.add_argument("--output-dir", "-o", required=True)
    j.add_argument("--stem", default=None, help="Output filename stem (default: input stem)")
    j.add_argument("--suite", default=None, help="Suite id, e.g. R2-S1 / R2-PSA-A")
    j.add_argument("--lid-path", default=None)
    j.add_argument("--math-backend", default=None, choices=["auto", "math_verify", "lighteval"])
    j.add_argument("--thinking-lang", default="en")
    j.add_argument("--lang-field", default="lang")
    j.add_argument("--answer-lang-field", default="target_answer_lang")
    j.set_defaults(func=_cmd_score_jsonl)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # argparse choices with None is awkward — normalize
    if getattr(args, "math_backend", None) is None and args.cmd == "score-jsonl":
        pass
    try:
        code = args.func(args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    except ImportError as e:
        print(f"error: {e}", file=sys.stderr)
        raise SystemExit(3) from e
    raise SystemExit(code)


if __name__ == "__main__":
    main()

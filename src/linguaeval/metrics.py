"""Record-level and aggregate metrics for multilingual math eval."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from linguaeval.lid import LanguageID
from linguaeval.math_score import score_math
from linguaeval.parse import has_think_format, split_think_answer


def score_record(
    row: dict[str, Any],
    *,
    lid: LanguageID,
    math_backend: str = "auto",
    thinking_lang: str = "en",
    answer_lang_field: str = "target_answer_lang",
) -> dict[str, Any]:
    """Score one generation record.

    Expected fields (flexible):
      - ``prediction`` or ``pred`` or composed from ``thinking``+``answer``
      - ``gold`` / ``gold_answer``
      - ``lang`` / ``target_answer_lang`` for answer-language target
      - optional pre-split ``thinking`` / ``answer``

    Returns a copy of ``row`` with added metric fields.
    """
    out = dict(row)
    gold = out.get("gold_answer", out.get("gold", ""))
    pred = out.get("prediction", out.get("pred"))
    if pred is None:
        th0 = out.get("thinking") or ""
        ans0 = out.get("answer") or ""
        if th0 or ans0:
            pred = f"<think>\n{th0}\n</think>\n{ans0}"
        else:
            pred = ""

    thinking = out.get("thinking")
    answer = out.get("answer")
    if thinking is None or answer is None:
        th, ans, closed = split_think_answer(str(pred))
        thinking = th if thinking is None else thinking
        answer = ans if answer is None else answer
        format_ok = closed or has_think_format(str(pred))
    else:
        format_ok = has_think_format(str(pred)) if pred else bool(thinking)

    target_ans_lang = (
        out.get(answer_lang_field)
        or out.get("lang")
        or out.get("input_lang")
        or "en"
    )

    acc = float(score_math(str(gold), str(pred), backend=math_backend)) > 0.5
    # Language on spans (method suite) + full-text consistency (protocol-A style)
    etr = bool(thinking) and lid.match(str(thinking), thinking_lang)
    # Answer spans are often just \boxed{n}; allow math-only "short" as TAR-OK.
    tar = bool(answer) and lid.match(
        str(answer), str(target_ans_lang), allow_math_short=True
    )
    consistency = lid.match(str(pred), str(target_ans_lang))
    think_lid = lid.predict(str(thinking)) if thinking else "empty"
    ans_lid = lid.predict(str(answer)) if answer else "empty"
    full_lid = lid.predict(str(pred)) if pred else "empty"

    joint = bool(format_ok and etr and tar and acc)
    joint_psa = bool(acc and consistency)  # Acc ∧ LID(full)==target

    out.update(
        {
            "prediction": pred,
            "thinking": thinking,
            "answer": answer,
            "gold_answer": gold,
            "target_answer_lang": target_ans_lang,
            "acc": acc,
            "etr": etr,
            "tar": tar,
            "format_ok": bool(format_ok),
            "joint": joint,
            "consistency": consistency,
            "joint_psa": joint_psa,
            "think_lid": think_lid,
            "answer_lid": ans_lid,
            "full_lid": full_lid,
            "math_backend": math_backend,
            "lid_backend": "fasttext",
            "score_version": "linguaeval_v1",
        }
    )
    return out


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if r.get(key)) / len(rows)


def aggregate_reports(
    rows: Iterable[dict[str, Any]],
    *,
    lang_field: str = "lang",
) -> dict[str, Any]:
    """Micro / macro / per-lang rates for Acc, ETR, TAR, Joint, consistency."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_rows = list(rows)
    for r in all_rows:
        by[str(r.get(lang_field) or r.get("target_answer_lang") or "?")].append(r)

    keys = ["acc", "etr", "tar", "format_ok", "joint", "consistency", "joint_psa"]
    per_lang = {
        lang: {"n": len(items), **{k: _rate(items, k) for k in keys}}
        for lang, items in sorted(by.items())
    }
    langs = list(per_lang)
    macro = {
        k: (sum(per_lang[l][k] for l in langs) / len(langs) if langs else 0.0) for k in keys
    }
    micro = {"n": len(all_rows), **{k: _rate(all_rows, k) for k in keys}}
    return {
        "score_version": "linguaeval_v1",
        "micro": micro,
        "macro": macro,
        "per_lang": per_lang,
        "n_langs": len(langs),
    }


def score_avg_at_k(
    gold: str,
    preds: list[str],
    *,
    lid: LanguageID,
    target_lang: str,
    math_backend: str = "auto",
    finish_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Protocol-A style metrics for k samples of one question."""
    k = len(preds)
    scores = [float(score_math(gold, p, backend=math_backend)) for p in preds]
    lids = [lid.predict(p) for p in preds]
    n_len = 0
    if finish_reasons:
        n_len = sum(1 for f in finish_reasons[:k] if f == "length")
    return {
        "k": k,
        "accuracy_at_k": (sum(1 for s in scores if s > 0.5) / k) if k else 0.0,
        "pass_at_k": float(any(s > 0.5 for s in scores)),
        "consistency": (sum(1 for c in lids if c == target_lang) / k) if k else 0.0,
        "finish_length": (n_len / k) if k else 0.0,
        "sample_scores": scores,
        "sample_lids": lids,
    }

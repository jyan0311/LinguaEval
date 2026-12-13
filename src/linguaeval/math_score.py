"""Math answer scoring via Math-Verify / lighteval (PSA-aligned).

Primary path: ``math_verify.parse`` + ``math_verify.verify``.
Optional path: lighteval ``compare_gold_target`` (identical to PSA Protocol A).

We do **not** use homemade regex number extractors for final reporting.
"""

from __future__ import annotations

import re
from typing import Any

from linguaeval.parse import strip_before_last_think_close

_LETTER_GOLD_RE = re.compile(r"^[A-H]$", re.IGNORECASE)


def _require_math_verify():
    try:
        from math_verify import parse, verify  # type: ignore
        from math_verify.parser import (  # type: ignore
            ExprExtractionConfig,
            LatexExtractionConfig,
        )
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "math-verify is required for professional Acc scoring. "
            "Install with: pip install 'linguaeval[score]'"
        ) from e
    return parse, verify, ExprExtractionConfig, LatexExtractionConfig


def extract_boxed_or_expr(pred: str) -> list[Any]:
    """Extract math expressions from a prediction (boxed preferred)."""
    parse, _, ExprExtractionConfig, LatexExtractionConfig = _require_math_verify()
    cleaned = strip_before_last_think_close(pred)
    return parse(
        cleaned,
        extraction_config=[
            LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=False),
            ExprExtractionConfig(try_extract_without_anchor=False),
        ],
    )


def extract_gold(gold: str) -> list[Any]:
    parse, _, ExprExtractionConfig, LatexExtractionConfig = _require_math_verify()
    g = (gold or "").strip()
    if _LETTER_GOLD_RE.fullmatch(g):
        return [g.upper()]
    return parse(
        g,
        extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()],
    )


def score_math(gold: str, pred: str, *, backend: str = "auto") -> float:
    """Return 1.0 if prediction matches gold under symbolic math verify, else 0.0.

    Parameters
    ----------
    gold, pred:
        Gold answer and model generation (may include think tags / prose).
    backend:
        ``auto`` — try math_verify, then lighteval.
        ``math_verify`` — HuggingFace Math-Verify only.
        ``lighteval`` — PSA Protocol A path (``compare_gold_target``).
    """
    backend = (backend or "auto").lower()
    if backend in ("auto", "lighteval"):
        try:
            return _score_lighteval(gold, pred)
        except ImportError:
            if backend == "lighteval":
                raise
    if backend in ("auto", "math_verify"):
        return _score_math_verify(gold, pred)
    raise ValueError(f"Unknown math scoring backend: {backend}")


def _score_math_verify(gold: str, pred: str) -> float:
    _, verify, *_ = _require_math_verify()
    try:
        g = extract_gold(str(gold))
        p = extract_boxed_or_expr(str(pred))
        if not g or not p:
            return 0.0
        return 1.0 if verify(g, p) else 0.0
    except Exception:
        return 0.0


def _score_lighteval(gold: str, pred: str) -> float:
    """Same pipeline as PSA ``score_mgsm_avg4.score_mgsm``."""
    try:
        from lighteval.metrics.utils.math_comparison import compare_gold_target
        from lighteval.metrics.utils.extractive_match_utils import (
            ExprExtractionConfig,
            LatexExtractionConfig,
            extract_target_from_pred,
            get_extraction_regexes,
        )
        from lighteval.utils.language import Language
    except ImportError as e:
        raise ImportError(
            "lighteval backend requested but not installed. "
            "Install with: pip install 'linguaeval[lighteval]'"
        ) from e

    g_raw = (gold or "").strip()
    if _LETTER_GOLD_RE.fullmatch(g_raw):
        g = [g_raw.upper()]
    else:
        g = extract_target_from_pred(
            g_raw,
            get_extraction_regexes(
                formatted_doc=None,
                target_types=[ExprExtractionConfig(), LatexExtractionConfig()],
                language=Language.ENGLISH,
            ),
        )
    cleaned = strip_before_last_think_close(pred)
    p = extract_target_from_pred(
        cleaned,
        get_extraction_regexes(
            formatted_doc=None,
            target_types=[
                LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=False),
                ExprExtractionConfig(try_extract_without_anchor=False),
            ],
            language=Language.ENGLISH,
        ),
    )
    if not g or not p:
        return 0.0
    try:
        return float(compare_gold_target(g, p))
    except Exception:
        return 0.0

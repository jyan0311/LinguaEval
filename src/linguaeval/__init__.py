"""LinguaEval: professional math scoring + fastText LID for multilingual eval."""

from __future__ import annotations

__version__ = "0.1.0"

from linguaeval.lid import LanguageID, lid_lang
from linguaeval.math_score import score_math, extract_boxed_or_expr
from linguaeval.metrics import score_record, aggregate_reports
from linguaeval.parse import split_think_answer

__all__ = [
    "__version__",
    "LanguageID",
    "lid_lang",
    "score_math",
    "extract_boxed_or_expr",
    "score_record",
    "aggregate_reports",
    "split_think_answer",
]

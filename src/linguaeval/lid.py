"""fastText language identification (PSA Protocol A aligned).

Default model: Facebook ``lid176`` fine-tuned / packaged as
``fasttext_lid176_flores.bin`` (same artifact used by PSA / opd2).

Environment:
  ``LINGUAEVAL_LID_PATH`` or ``LID_PATH`` — path to the ``.bin`` model.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

# ISO-639-3 (or fastText) → short codes used in MGSM / Reasoning2
ISO3_TO_SHORT = {
    "eng": "en",
    "jpn": "ja",
    "tha": "th",
    "swh": "sw",
    "swa": "sw",
    "zho": "zh",
    "yue": "zh",
    "cmn": "zh",
    "fra": "fr",
    "fre": "fr",
    "deu": "de",
    "ger": "de",
    "spa": "es",
    "rus": "ru",
    "kor": "ko",
    "ben": "bn",
    "tel": "te",
    "arb": "ar",
    "ara": "ar",
}

LETTERISH_RE = re.compile(
    r"[\w\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f\uac00-\ud7af\u1200-\u137f]"
)
BOXED_RE = re.compile(r"\\+boxed\{[^}]*\}")
INLINE_MATH_RE = re.compile(r"\$[^$]*\$")
DISPLAY_MATH_RE = re.compile(r"\$\$.*?\$\$", re.S)


def _default_lid_path() -> Path | None:
    for key in ("LINGUAEVAL_LID_PATH", "LID_PATH"):
        v = os.environ.get(key)
        if v:
            return Path(v)
    # Common cluster locations (optional convenience; never required in git)
    candidates = [
        Path(__file__).resolve().parents[2] / "models" / "lid" / "fasttext_lid176_flores.bin",
        Path("/home/jyan0311/mg61_scratch/jyan_scratch/opd2_runs/models/lid/fasttext_lid176_flores.bin"),
        Path("/scratch/mg61/jyan_scratch/opd2_runs/models/lid/fasttext_lid176_flores.bin"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def preprocess_for_lid(text: str) -> str:
    """Strip boxed answers and math spans before LID (PSA rule)."""
    t = BOXED_RE.sub(" ", text or "")
    t = INLINE_MATH_RE.sub(" ", t)
    t = DISPLAY_MATH_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class LanguageID:
    """Lazy-loaded fastText LID wrapper."""

    def __init__(self, model_path: str | Path | None = None, *, min_letterish: int = 25):
        path = Path(model_path) if model_path else _default_lid_path()
        if path is None or not path.is_file():
            raise FileNotFoundError(
                "fastText LID model not found. Set LINGUAEVAL_LID_PATH or LID_PATH "
                "to fasttext_lid176_flores.bin (see README / scripts/download_lid.sh)."
            )
        try:
            import numpy as np

            # fasttext-wheel + NumPy 2.x: predict() uses np.array(..., copy=False)
            if not getattr(np, "_linguaeval_fasttext_patch", False):
                _orig = np.array

                def _array(obj, *args, **kwargs):
                    if kwargs.get("copy") is False:
                        kwargs = dict(kwargs)
                        kwargs.pop("copy")
                        return np.asarray(obj, *args, **kwargs)
                    return _orig(obj, *args, **kwargs)

                np.array = _array  # type: ignore[assignment]
                np._linguaeval_fasttext_patch = True  # type: ignore[attr-defined]

            import fasttext  # type: ignore

            fasttext.FastText.eprint = lambda *_a, **_k: None  # silence warnings
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "fasttext is required for language ID. "
                "Install with: pip install 'linguaeval[lid]'"
            ) from e
        self.model_path = Path(path)
        self.min_letterish = min_letterish
        self._lid: Any = fasttext.load_model(str(self.model_path))

    def predict(self, text: str, *, k: int = 1) -> str:
        """Return short language code, ``short`` (too little text), or raw code."""
        t = preprocess_for_lid(text)
        if len(LETTERISH_RE.findall(t)) < self.min_letterish:
            return "short"
        labels, _ = self._lid.predict(t.replace("\n", " ")[:4000], k=k)
        code = labels[0].replace("__label__", "").split("_")[0]
        return ISO3_TO_SHORT.get(code, code)

    def match(self, text: str, expected: str, *, allow_math_short: bool = False) -> bool:
        """True iff predicted language equals ``expected``.

        If ``allow_math_short`` and the span is too short after stripping math
        (common for ``\\boxed{18}``-only answers), treat as language-neutral OK.
        """
        pred = self.predict(text)
        if pred == expected:
            return True
        if allow_math_short and pred == "short":
            return True
        return False


# Module-level convenience (lazy singleton)
_DEFAULT: LanguageID | None = None


def get_default_lid(model_path: str | Path | None = None) -> LanguageID:
    global _DEFAULT
    if model_path is not None:
        return LanguageID(model_path)
    if _DEFAULT is None:
        _DEFAULT = LanguageID()
    return _DEFAULT


def lid_lang(text: str, lid: LanguageID | None = None, *, model_path: str | Path | None = None) -> str:
    """Predict language of ``text`` with PSA-compatible preprocessing."""
    eng = lid or get_default_lid(model_path)
    return eng.predict(text)

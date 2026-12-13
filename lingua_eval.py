from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class AccuracyMetrics:
    total: int
    correct_answers: int
    correct_languages: int
    jointly_correct: int

    @property
    def answer_accuracy(self) -> float:
        return self.correct_answers / self.total if self.total else 0.0

    @property
    def language_accuracy(self) -> float:
        return self.correct_languages / self.total if self.total else 0.0

    @property
    def joint_accuracy(self) -> float:
        return self.jointly_correct / self.total if self.total else 0.0

    def as_dict(self) -> dict[str, int | float]:
        return {
            "total": self.total,
            "correct_answers": self.correct_answers,
            "answer_accuracy": self.answer_accuracy,
            "correct_languages": self.correct_languages,
            "language_accuracy": self.language_accuracy,
            "jointly_correct": self.jointly_correct,
            "joint_accuracy": self.joint_accuracy,
        }


@dataclass(frozen=True)
class EvaluationResult:
    overall: AccuracyMetrics
    by_language: Mapping[str, AccuracyMetrics]

    def as_dict(self) -> dict[str, object]:
        return {
            "overall": self.overall.as_dict(),
            "by_language": {
                language: metrics.as_dict()
                for language, metrics in sorted(self.by_language.items())
            },
        }


def _normalize_language(language: object, index: int, field: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise ValueError(f"record {index}: {field} must be a non-empty string")
    return language.strip().replace("_", "-").lower()


def evaluate(
    records: Iterable[Mapping[str, object]],
) -> EvaluationResult:
    """Evaluate answer and language predictions.

    Each record must contain ``expected_answer``, ``predicted_answer``,
    ``expected_language``, and ``predicted_language``. Answers are compared
    exactly; language tags are trimmed and compared case-insensitively, with
    underscores treated as hyphens. Per-language metrics are grouped by the
    normalized expected language.
    """
    counts: dict[str, list[int]] = {}
    overall = [0, 0, 0, 0]

    required_fields = (
        "expected_answer",
        "predicted_answer",
        "expected_language",
        "predicted_language",
    )
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        missing = [field for field in required_fields if field not in record]
        if missing:
            raise ValueError(
                f"record {index} is missing required fields: {', '.join(missing)}"
            )

        language = _normalize_language(
            record["expected_language"], index, "expected_language"
        )
        predicted_language = _normalize_language(
            record["predicted_language"], index, "predicted_language"
        )
        answer_correct = record["expected_answer"] == record["predicted_answer"]
        language_correct = language == predicted_language
        joint_correct = answer_correct and language_correct

        language_counts = counts.setdefault(language, [0, 0, 0, 0])
        for values in (overall, language_counts):
            values[0] += 1
            values[1] += answer_correct
            values[2] += language_correct
            values[3] += joint_correct

    def metrics(values: list[int]) -> AccuracyMetrics:
        return AccuracyMetrics(*values)

    return EvaluationResult(
        overall=metrics(overall),
        by_language={language: metrics(values) for language, values in counts.items()},
    )

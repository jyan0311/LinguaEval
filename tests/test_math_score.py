import pytest

pytest.importorskip("math_verify")

from linguaeval.math_score import score_math


@pytest.mark.parametrize(
    "gold,pred,expect",
    [
        ("18", r"The answer is \boxed{18}", 1.0),
        ("18", r"\boxed{19}", 0.0),
        ("18", "<think>compute</think>\n\\boxed{18}", 1.0),
    ],
)
def test_score_math_verify(gold, pred, expect):
    assert score_math(gold, pred, backend="math_verify") == expect

from linguaeval.parse import has_think_format, split_think_answer, strip_before_last_think_close


def test_split_closed_think():
    th, ans, ok = split_think_answer("<think>hello</think>\n18")
    assert ok
    assert th == "hello"
    assert ans == "18"


def test_split_no_think():
    th, ans, ok = split_think_answer("answer is 18")
    assert not ok
    assert th == ""
    assert "18" in ans


def test_strip_before_last_think_close():
    assert strip_before_last_think_close("aa</think>\n\\boxed{3}") == "\\boxed{3}"


def test_has_think_format():
    assert has_think_format("<think>x</think>y")
    assert not has_think_format("no tags")

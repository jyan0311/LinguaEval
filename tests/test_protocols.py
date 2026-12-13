from linguaeval.protocols import SUITES, get_suite


def test_suites_registered():
    assert "R2-PSA-A" in SUITES
    assert "R2-S1" in SUITES
    assert "R2-T1" in SUITES


def test_get_suite():
    s = get_suite("R2-PSA-A")
    assert s.n_samples == 4
    assert s.temperature == 0.6
    assert s.enable_thinking is False

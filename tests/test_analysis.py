"""통계 검정 해석 함수의 경계값을 검증합니다."""

from src.analysis import interpret_p_value


def test_interpret_p_value_significant():
    result = interpret_p_value(0.01, 0.05)
    assert "귀무가설을 기각" in result
    assert "유의합니다" in result


def test_interpret_p_value_not_significant():
    result = interpret_p_value(0.20, 0.05)
    assert "근거가 부족" in result
    assert "유의하다고 보기 어렵습니다" in result

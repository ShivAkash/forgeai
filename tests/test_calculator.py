import pytest

from forgeai.tools.calculator import CalculatorError, calculate


def test_calculate_basic_arithmetic():
    assert calculate("(12 + 8) * 2") == 40


def test_calculator_rejects_code_execution():
    with pytest.raises(CalculatorError):
        calculate("__import__('os').system('echo unsafe')")


def test_calculator_rejects_excessive_exponent():
    with pytest.raises(CalculatorError, match="Exponent"):
        calculate("2 ** 101")

"""Price/return conversion and compounding tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
import pytest

from metriq.core.returns import (
    FillPolicy,
    ReturnKind,
    as_fill_policy,
    as_return_kind,
    comp,
    compsum,
    excess_returns,
    log_returns,
    log_returns_unchecked,
    simple_returns,
    simple_returns_unchecked,
    to_prices,
    to_returns,
)

pytestmark = pytest.mark.unit

PRICES = np.array([100.0, 110.0, 99.0, 100.0])
RETURNS = np.array([np.nan, 0.10, -0.10, 100.0 / 99.0 - 1.0])


def test_simple_returns() -> None:
    """Simple returns use ratio minus one and leave the first value NaN."""
    result = simple_returns(PRICES)
    assert np.isnan(result[0])
    assert result[1:] == pytest.approx(RETURNS[1:])
    assert simple_returns([]).size == 0


def test_to_returns_dispatches_on_kind() -> None:
    """The explicit kind selects simple or log returns."""
    assert to_returns(PRICES) == pytest.approx(simple_returns(PRICES), nan_ok=True)
    assert to_returns(PRICES, kind="log") == pytest.approx(log_returns(PRICES), nan_ok=True)
    with pytest.raises(ValueError, match="kind must be"):
        to_returns(PRICES, kind=cast("ReturnKind", "other"))


def test_log_returns() -> None:
    """Log returns are the log of the price ratio."""
    result = log_returns(PRICES)
    assert np.isnan(result[0])
    assert result[1:] == pytest.approx(np.log1p(RETURNS[1:]))
    assert log_returns([]).size == 0


@pytest.mark.parametrize("function", [simple_returns, log_returns])
def test_price_conversion_rejects_non_positive_prices(
    function: Callable[[object], np.ndarray],
) -> None:
    """Return conversion requires strictly positive observed prices."""
    with pytest.raises(ValueError, match="strictly positive"):
        function([100.0, 0.0])
    with pytest.raises(ValueError, match="strictly positive"):
        function([100.0, -5.0])


def test_unchecked_return_conversion_accepts_non_positive_prices() -> None:
    """Compatibility adapter conversion tolerates bankruptcy equity curves."""
    prices = np.array([-100.0, -50.0, 0.0])
    simple = simple_returns_unchecked(prices)
    assert np.isnan(simple[0])
    np.testing.assert_allclose(simple[1:], [-0.5, -1.0])
    log = log_returns_unchecked(prices)
    assert np.isnan(log[0])
    assert log[1] == pytest.approx(np.log(0.5))
    assert log[2] == -np.inf
    np.testing.assert_allclose(simple_returns_unchecked(PRICES), simple_returns(PRICES))
    np.testing.assert_allclose(log_returns_unchecked(PRICES), log_returns(PRICES))


def test_to_prices_simple_same_length() -> None:
    """Without a baseline, the path starts at the first applied return."""
    result = to_prices([0.10, -0.10], start=100.0)
    assert result.tolist() == pytest.approx([110.0, 99.0])
    assert to_prices([np.nan, 0.10], start=100.0).tolist() == pytest.approx([100.0, 110.0])


def test_to_prices_simple_with_baseline() -> None:
    """A prepended baseline allows complete return reconstruction."""
    result = to_prices([0.10, -0.10], start=100.0, prepend_baseline=True)
    assert result.tolist() == pytest.approx([100.0, 110.0, 99.0])
    assert simple_returns(result)[1:] == pytest.approx([0.10, -0.10])


def test_to_prices_log_round_trip() -> None:
    """Log prices invert through log returns."""
    returns = np.array([0.05, -0.02, 0.01])
    prices = to_prices(returns, kind="log", start=50.0, prepend_baseline=True)
    assert prices[0] == 50.0
    assert log_returns(prices)[1:] == pytest.approx(returns)


def test_to_prices_nan_policies() -> None:
    """Missing returns either carry the curve or poison later levels."""
    returns = np.array([0.10, np.nan, 0.10])
    zero = to_prices(returns)
    assert zero.tolist() == pytest.approx([110.0, 110.0, 121.0])
    propagated = to_prices(returns, nan_policy="propagate")
    assert np.isfinite(propagated[0])
    assert np.isnan(propagated[1:]).all()
    log_propagated = to_prices(np.array([0.1, np.nan]), kind="log", nan_policy="propagate")
    assert np.isnan(log_propagated[1])


def test_to_prices_rejects_bad_log_return() -> None:
    """A log return of -100% or worse is invalid."""
    with pytest.raises(ValueError, match="greater than -1"):
        to_prices([-1.0], kind="log")


@pytest.mark.parametrize("start", [0.0, -1.0, np.nan, np.inf])
def test_to_prices_rejects_bad_start(start: float) -> None:
    """Starting levels must be finite and positive."""
    with pytest.raises(ValueError, match="start must be finite and positive"):
        to_prices([0.1], start=start)


def test_to_prices_rejects_bad_kind_and_policy() -> None:
    """Kinds and NaN policies are validated."""
    with pytest.raises(ValueError, match="kind must be"):
        to_prices([0.1], kind=cast("ReturnKind", "other"))
    with pytest.raises(ValueError, match="nan_policy must be"):
        to_prices([0.1], nan_policy=cast("FillPolicy", "other"))


def test_comp_simple_and_log() -> None:
    """Compounding multiplies simple growth factors or exponentiates log sums."""
    returns = np.array([0.10, -0.10])
    assert comp(returns) == pytest.approx(0.99 - 1.0)
    assert comp(np.log1p(returns), kind="log") == pytest.approx(0.99 - 1.0)


def test_comp_nan_policies() -> None:
    """Missing values either propagate or are skipped."""
    returns = np.array([0.10, np.nan, 0.10])
    assert np.isnan(comp(returns))
    assert comp(returns, nan_policy="zero") == pytest.approx(1.21 - 1.0)
    assert np.isnan(comp([]))
    assert np.isnan(comp([np.nan]))
    assert comp(np.array([0.1, np.nan]), kind="log", nan_policy="zero") == pytest.approx(
        np.expm1(0.1)
    )


def test_compsum_simple() -> None:
    """Cumulative simple returns compound the equity curve."""
    result = compsum([0.10, -0.10, 0.05])
    assert result == pytest.approx([0.10, 0.99 - 1.0, 0.99 * 1.05 - 1.0])


def test_compsum_nan_policies() -> None:
    """Missing returns are either flat or poison the curve from that point."""
    returns = np.array([0.10, np.nan, 0.10])
    assert compsum(returns).tolist() == pytest.approx([0.10, 0.10, 0.21])
    propagated = compsum(returns, nan_policy="propagate")
    assert propagated[0] == pytest.approx(0.10)
    assert np.isnan(propagated[1:]).all()
    assert (
        compsum([0.1, np.nan], kind="log", nan_policy="propagate")[1]
        != compsum([0.1, np.nan], kind="log")[1]
    )
    assert np.isnan(compsum([np.nan], nan_policy="propagate")).all()
    no_gaps = compsum([0.1, 0.2], nan_policy="propagate")
    assert no_gaps == pytest.approx([0.1, 1.1 * 1.2 - 1.0])
    assert compsum([], kind="log").size == 0


def test_excess_returns_scalar() -> None:
    """A scalar annual rate is deannualized before subtraction."""
    returns = np.array([0.01, 0.02])
    rate = (1.05) ** (1 / 252) - 1
    assert excess_returns(returns, 0.05, annualization=252) == pytest.approx(returns - rate)
    assert excess_returns(returns, 0.0) == pytest.approx(returns)


def test_excess_returns_series_and_drop_first() -> None:
    """A per-period rate series is aligned positionally and can drop the first value."""
    returns = np.array([0.01, 0.02, 0.03])
    rf = np.array([0.001, np.nan, 0.001])
    np.testing.assert_allclose(
        excess_returns(returns, rf), np.array([0.009, np.nan, 0.029]), equal_nan=True
    )
    dropped = excess_returns(returns, 0.0, drop_first=True)
    assert np.isnan(dropped[0])
    assert dropped[1:] == pytest.approx(returns[1:])
    assert excess_returns([], 0.0).size == 0


def test_excess_returns_validation() -> None:
    """Annualization and rate shapes are validated."""
    with pytest.raises(ValueError, match="annualization is required"):
        excess_returns([0.01], 0.05)
    with pytest.raises(ValueError, match="annualization must be positive"):
        excess_returns([0.01], 0.05, annualization=0)
    with pytest.raises(ValueError, match="rf must be finite"):
        excess_returns([0.01], float("inf"))
    with pytest.raises(ValueError, match="does not match"):
        excess_returns([0.01], np.array([0.1, 0.2]))


def test_kind_and_policy_helpers() -> None:
    """The explicit kind/policy helpers normalize and validate."""
    assert as_return_kind("simple") == "simple"
    assert as_return_kind("log") == "log"
    with pytest.raises(ValueError, match="kind must be"):
        as_return_kind("other")
    assert as_fill_policy("zero") == "zero"
    assert as_fill_policy("propagate") == "propagate"
    with pytest.raises(ValueError, match="nan_policy must be"):
        as_fill_policy("other")

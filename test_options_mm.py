from datetime import date

import pandas as pd
import pytest

from options_mm import (
    OptionContract,
    OptionMarketMakerConfig,
    backtest_option_market_making,
    black_scholes_price_delta,
)


def _market_data():
    times = pd.to_datetime(
        ["2025-01-01 09:00", "2025-01-01 09:02", "2025-01-01 09:04"]
    )
    option_book = pd.DataFrame(
        {
            "Buy_Price": [70, 70, 70],
            "Sell_Price": [90, 90, 90],
            "Buy_Vol": [100, 100, 100],
            "Sell_Vol": [100, 100, 100],
        },
        index=pd.MultiIndex.from_arrays(
            [times, [1, 1, 1]], names=["DateTime", "Depth"]
        ),
    )
    underlying_book = pd.DataFrame(
        {
            "Buy_Price": [999, 999, 999],
            "Sell_Price": [1001, 1001, 1001],
            "Buy_Vol": [1000, 1000, 1000],
            "Sell_Vol": [1000, 1000, 1000],
        },
        index=pd.MultiIndex.from_arrays(
            [times, [1, 1, 1]], names=["DateTime", "Depth"]
        ),
    )
    option_trades = pd.DataFrame(
        {"Price": [60, 90], "Volume": [10, 10]},
        index=pd.DatetimeIndex(
            ["2025-01-01 09:01", "2025-01-01 09:03"], name="DateTime"
        ),
    )
    return option_book, option_trades, underlying_book


def test_black_scholes_call_price_and_delta():
    price, delta = black_scholes_price_delta(
        spot=100,
        strike=100,
        time_years=1,
        risk_free_rate=0,
        volatility=0.2,
        option_type="call",
    )

    assert price == pytest.approx(7.965567, rel=1e-6)
    assert delta == pytest.approx(0.53982784, rel=1e-6)


def test_expired_option_returns_intrinsic_value_and_delta():
    call_price, call_delta = black_scholes_price_delta(
        120, 100, 0, 0.2, 0.3, "call"
    )
    put_price, put_delta = black_scholes_price_delta(
        80, 100, 0, 0.2, 0.3, "put"
    )

    assert (call_price, call_delta) == (20, 1)
    assert (put_price, put_delta) == (20, -1)


def test_option_backtest_caps_long_inventory_and_rebalances_delta():
    option_book, option_trades, underlying_book = _market_data()
    contract = OptionContract(
        symbol="OPT",
        underlying_symbol="UND",
        option_type="put",
        strike=1000,
        expiry=date(2026, 1, 1),
        multiplier=1000,
    )
    config = OptionMarketMakerConfig(
        annual_volatility=0.2,
        risk_free_rate=0.0,
        option_tick_size=1,
        order_size=2,
        max_inventory=1,
        execution_fraction=0.1,
    )

    quotes, fills, hedges, summary = backtest_option_market_making(
        option_book, option_trades, underlying_book, contract, config
    )

    assert len(quotes) == 2
    assert list(fills["side"]) == ["buy", "sell"]
    assert list(fills["contracts"]) == [1, 1]
    assert summary["option_inventory"] == 0
    assert summary["max_abs_option_inventory"] == 1
    assert list(hedges["side"]) == ["buy", "sell"]
    assert summary["fees"] == 0


def test_option_metadata_and_market_inputs_are_validated():
    with pytest.raises(ValueError, match="option_type"):
        OptionContract("OPT", "UND", "straddle", 100, date(2026, 1, 1), 1000)

    with pytest.raises(ValueError, match="positive"):
        black_scholes_price_delta(100, 100, 1, 0, 0, "call")

    option_book, option_trades, underlying_book = _market_data()
    contract = OptionContract("OPT", "UND", "call", 1000, date(2026, 1, 1), 1000)
    with pytest.raises(ValueError, match="underlying history"):
        backtest_option_market_making(
            option_book,
            option_trades,
            underlying_book.iloc[1:],
            contract,
            OptionMarketMakerConfig(0.2, 0),
        )

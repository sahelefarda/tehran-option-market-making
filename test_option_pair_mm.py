from datetime import date

import pandas as pd
import pytest

from option_pair_mm import (
    OptionPairConfig,
    backtest_option_pair_market_making,
    delta_neutral_put_position,
)
from options_mm import OptionContract


def _market_data(put_trade_prices=(60, 90)):
    times = pd.to_datetime(
        ["2025-01-01 09:00", "2025-01-01 09:02", "2025-01-01 09:04"]
    )

    def option_book():
        return pd.DataFrame(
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

    def trades(prices):
        return pd.DataFrame(
            {"Price": prices, "Volume": [10, 10]},
            index=pd.DatetimeIndex(
                ["2025-01-01 09:01", "2025-01-01 09:03"], name="DateTime"
            ),
        )

    return option_book(), trades([60, 90]), option_book(), trades(put_trade_prices), underlying_book


def _contracts():
    expiry = date(2026, 1, 1)
    return (
        OptionContract("CALL", "اهرم", "call", 1000, expiry, 1000),
        OptionContract("PUT", "اهرم", "put", 1000, expiry, 1000),
    )


def _config(**overrides):
    values = {
        "annual_volatility": 0.2,
        "risk_free_rate": 0.0,
        "call_tick_size": 1,
        "put_tick_size": 1,
        "call_multiplier": 1000,
        "put_multiplier": 1000,
        "buy_fee_rate": 0.001,
        "sell_fee_rate": 0.002,
        "call_order_size": 2,
        "put_order_size": 2,
        "max_inventory": 2,
        "execution_fraction": 0.1,
    }
    return OptionPairConfig(**(values | overrides))


def test_delta_sizes_put_leg_using_call_delta_and_contract_multipliers():
    assert delta_neutral_put_position(
        call_position=2,
        call_delta=0.6,
        put_delta=-0.4,
        call_multiplier=1000,
        put_multiplier=1000,
    ) == 3


def test_pair_fills_only_when_both_legs_trade_through_and_charges_side_fees():
    data = _market_data()
    call, put = _contracts()

    quotes, fills, summary = backtest_option_pair_market_making(
        *data, call, put, _config()
    )

    assert len(quotes) == 2
    assert list(fills["side"]) == ["buy", "sell"]
    assert list(fills["call_contracts"]) == [1, 1]
    assert list(fills["put_contracts"]) == [1, 1]
    assert fills.iloc[0]["call_fee"] == pytest.approx(
        fills.iloc[0]["call_price"] * fills.iloc[0]["call_contracts"] * 1000 * 0.001
    )
    assert fills.iloc[1]["put_fee"] == pytest.approx(
        fills.iloc[1]["put_price"] * fills.iloc[1]["put_contracts"] * 1000 * 0.002
    )
    assert summary["buy_fees"] == pytest.approx(
        fills.loc[fills["side"] == "buy", "fee"].sum()
    )
    assert summary["sell_fees"] == pytest.approx(
        fills.loc[fills["side"] == "sell", "fee"].sum()
    )
    assert summary["fees"] == pytest.approx(fills["fee"].sum())
    assert summary["call_inventory"] == summary["put_inventory"] == 0


def test_single_leg_trade_through_does_not_open_unhedged_position():
    data = _market_data(put_trade_prices=(80, 80))
    call, put = _contracts()

    _, fills, summary = backtest_option_pair_market_making(
        *data, call, put, _config()
    )

    assert fills.empty
    assert summary["call_inventory"] == summary["put_inventory"] == 0
    assert summary["fees"] == 0


def test_pair_requires_matching_underlying_strike_and_expiry():
    call, put = _contracts()
    mismatched_put = OptionContract("PUT", "اهرم", "put", 1100, put.expiry, 1000)
    with pytest.raises(ValueError, match="same strike"):
        backtest_option_pair_market_making(
            *_market_data(), call, mismatched_put, _config()
        )

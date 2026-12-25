import pandas as pd
import pytest

from tehran_mm import (
    MarketMakerConfig,
    backtest_market_making,
    normalize_order_book,
    normalize_trades,
)


def _inputs():
    times = pd.to_datetime(
        ["2025-01-01 09:00", "2025-01-01 09:02", "2025-01-01 09:04"]
    )
    book = pd.DataFrame(
        {
            "Buy_Price": [100, 100, 100],
            "Sell_Price": [102, 102, 102],
            "Buy_Vol": [500, 500, 500],
            "Sell_Vol": [500, 500, 500],
        },
        index=pd.MultiIndex.from_arrays([times, [1, 1, 1]], names=["DateTime", "Depth"]),
    )
    trades = pd.DataFrame(
        {"Price": [99, 103], "Volume": [100, 100]},
        index=pd.DatetimeIndex(
            ["2025-01-01 09:01", "2025-01-01 09:03"], name="DateTime"
        ),
    )
    return book, trades


def test_finpy_tse_order_book_and_trade_shapes_are_normalized():
    book, trades = _inputs()

    normalized_book = normalize_order_book(book)
    normalized_trades = normalize_trades(trades)

    assert len(normalized_book) == 3
    assert normalized_book.iloc[0]["best_bid"] == 100
    assert len(normalized_trades) == 2
    assert normalized_trades.iloc[1]["price"] == 103


def test_backtest_replays_trade_throughs_with_inventory_and_fees():
    book, trades = _inputs()
    config = MarketMakerConfig(
        tick_size=1,
        order_size=20,
        max_inventory=10,
        execution_fraction=0.5,
        fee_rate=0.01,
    )

    quotes, fills, summary = backtest_market_making(book, trades, config)

    assert len(quotes) == 2
    assert list(fills["side"]) == ["buy", "sell"]
    assert list(fills["volume"]) == [10, 10]
    assert summary["ending_inventory"] == 0
    assert summary["max_inventory"] == 10
    assert summary["fees"] == pytest.approx(20.2)
    assert summary["net_pnl"] == pytest.approx(-0.2)


def test_rejects_invalid_configuration_and_missing_market_data():
    with pytest.raises(ValueError, match="tick_size"):
        MarketMakerConfig(tick_size=0)

    with pytest.raises(ValueError, match="at least two"):
        backtest_market_making(
            pd.DataFrame(
                {
                    "Buy_Price": [100],
                    "Sell_Price": [102],
                    "Buy_Vol": [10],
                    "Sell_Vol": [10],
                },
                index=pd.DatetimeIndex(["2025-01-01 09:00"], name="DateTime"),
            ),
            pd.DataFrame(
                {"Price": [101], "Volume": [10]},
                index=pd.DatetimeIndex(["2025-01-01 09:00"], name="DateTime"),
            ),
        )

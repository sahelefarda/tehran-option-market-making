"""Research backtest for a long-only Tehran Stock Exchange market maker."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class MarketMakerConfig:
    tick_size: float = 1.0
    order_size: int = 100
    max_inventory: int = 1_000
    lot_size: int = 1
    min_half_spread_ticks: int = 1
    volatility_multiplier: float = 1.0
    inventory_skew: float = 0.5
    volatility_lookback: int = 20
    execution_fraction: float = 0.1
    fee_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if min(self.order_size, self.max_inventory, self.lot_size) <= 0:
            raise ValueError("order_size, max_inventory, and lot_size must be positive")
        if self.min_half_spread_ticks < 1 or self.volatility_lookback < 2:
            raise ValueError("spread ticks must be >= 1 and volatility_lookback >= 2")
        if self.volatility_multiplier < 0 or self.inventory_skew < 0:
            raise ValueError("volatility_multiplier and inventory_skew cannot be negative")
        if not 0 <= self.execution_fraction <= 1:
            raise ValueError("execution_fraction must be between 0 and 1")
        if self.fee_rate < 0:
            raise ValueError("fee_rate cannot be negative")


def _timestamp_frame(data: pd.DataFrame, label: str) -> pd.DataFrame:
    if data is None or data.empty:
        raise ValueError(f"{label} data is empty")

    frame = data.copy()
    if not isinstance(frame.index, pd.RangeIndex):
        frame = frame.reset_index()

    names = {str(column).strip().lower(): column for column in frame.columns}
    time_column = next(
        (names[name] for name in ("timestamp", "datetime", "date_time", "date") if name in names),
        None,
    )
    if time_column is None:
        raise ValueError(f"{label} data must include a timestamp or datetime index")

    frame = frame.rename(columns={time_column: "timestamp"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    return frame.reset_index(drop=True)


def _column_map(frame: pd.DataFrame) -> dict[str, str]:
    return {str(column).strip().lower(): column for column in frame.columns}


def normalize_order_book(order_book: pd.DataFrame) -> pd.DataFrame:
    """Convert finpy-tse order-book history to best-level, timestamped rows."""
    frame = _timestamp_frame(order_book, "order-book")
    columns = _column_map(frame)

    if "depth" in columns:
        frame = frame[frame[columns["depth"]] == 1].copy()
        columns = _column_map(frame)

    required = {
        "buy_price": "best_bid",
        "sell_price": "best_ask",
        "buy_vol": "bid_size",
        "sell_vol": "ask_size",
    }
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"order-book data is missing columns: {', '.join(missing)}")

    normalized = frame[["timestamp"]].copy()
    for source, target in required.items():
        normalized[target] = pd.to_numeric(frame[columns[source]], errors="coerce")
    for source, target in (("day_ll", "lower_limit"), ("day_ul", "upper_limit")):
        normalized[target] = (
            pd.to_numeric(frame[columns[source]], errors="coerce")
            if source in columns
            else float("nan")
        )
    normalized = normalized.dropna(
        subset=["best_bid", "best_ask", "bid_size", "ask_size"]
    )
    normalized = normalized[
        (normalized["best_bid"] > 0)
        & (normalized["best_ask"] >= normalized["best_bid"])
        & (normalized["bid_size"] >= 0)
        & (normalized["ask_size"] >= 0)
    ]
    return (
        normalized.drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def normalize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Convert finpy-tse intraday trades to timestamped price/volume rows."""
    frame = _timestamp_frame(trades, "trade")
    columns = _column_map(frame)
    missing = [name for name in ("price", "volume") if name not in columns]
    if missing:
        raise ValueError(f"trade data is missing columns: {', '.join(missing)}")

    normalized = frame[["timestamp"]].copy()
    normalized["price"] = pd.to_numeric(frame[columns["price"]], errors="coerce")
    normalized["volume"] = pd.to_numeric(frame[columns["volume"]], errors="coerce")
    normalized = normalized.dropna(subset=["price", "volume"])
    normalized = normalized[(normalized["price"] > 0) & (normalized["volume"] > 0)]
    return normalized.sort_values("timestamp").reset_index(drop=True)


def _floor_tick(price: float, tick_size: float) -> float:
    return round(math.floor(price / tick_size + 1e-12) * tick_size, 8)


def _ceil_tick(price: float, tick_size: float) -> float:
    return round(math.ceil(price / tick_size - 1e-12) * tick_size, 8)


def _floor_lot(volume: int, lot_size: int) -> int:
    if volume <= 0:
        return 0
    return (volume // lot_size) * lot_size


def backtest_market_making(
    order_book: pd.DataFrame,
    trades: pd.DataFrame,
    config: MarketMakerConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Replay snapshots and trades; only trade-throughs can fill resting quotes."""
    config = config or MarketMakerConfig()
    book = normalize_order_book(order_book)
    tape = normalize_trades(trades)
    if len(book) < 2:
        raise ValueError("at least two valid order-book snapshots are required")
    if tape.empty:
        raise ValueError("at least one valid intraday trade is required")

    book["mid"] = (book["best_bid"] + book["best_ask"]) / 2.0
    total_size = book["bid_size"] + book["ask_size"]
    book["microprice"] = book["mid"]
    valid_sizes = total_size > 0
    book.loc[valid_sizes, "microprice"] = (
        book.loc[valid_sizes, "best_ask"] * book.loc[valid_sizes, "bid_size"]
        + book.loc[valid_sizes, "best_bid"] * book.loc[valid_sizes, "ask_size"]
    ) / total_size[valid_sizes]

    ratios = book["mid"] / book["mid"].shift(1)
    log_returns = ratios.where(ratios > 0).map(math.log)
    book["volatility"] = (
        log_returns.rolling(config.volatility_lookback, min_periods=2)
        .std()
        .shift(1)
        .fillna(0.0)
    )

    position = 0
    cash = 0.0
    total_fees = 0.0
    fills: list[dict[str, Any]] = []
    quotes: list[dict[str, Any]] = []
    trade_cursor = 0
    peak_inventory = 0
    skipped_crossed_quotes = 0

    tape_times = tape["timestamp"].tolist()
    tape_prices = tape["price"].astype(float).tolist()
    tape_volumes = tape["volume"].astype(float).tolist()

    for index in range(len(book) - 1):
        row = book.iloc[index]
        quote_time = row["timestamp"]
        next_time = book.iloc[index + 1]["timestamp"]
        mid = float(row["mid"])
        half_spread = max(
            config.tick_size * config.min_half_spread_ticks,
            mid * float(row["volatility"]) * config.volatility_multiplier,
        )
        skew_ratio = min(max(position / config.max_inventory, -1.0), 1.0)
        center = float(row["microprice"]) - (
            config.inventory_skew * skew_ratio * half_spread
        )
        bid = _floor_tick(center - half_spread, config.tick_size)
        ask = _ceil_tick(center + half_spread, config.tick_size)

        if pd.notna(row["lower_limit"]):
            bid = max(bid, float(row["lower_limit"]))
        if pd.notna(row["upper_limit"]):
            ask = min(ask, float(row["upper_limit"]))

        bid = min(bid, float(row["best_ask"]) - config.tick_size)
        ask = max(ask, float(row["best_bid"]) + config.tick_size)
        if bid <= 0 or ask <= bid:
            skipped_crossed_quotes += 1
            continue

        quotes.append(
            {
                "timestamp": quote_time,
                "mid": mid,
                "microprice": float(row["microprice"]),
                "bid": bid,
                "ask": ask,
                "inventory": position,
                "volatility": float(row["volatility"]),
            }
        )
        bid_remaining = config.order_size
        ask_remaining = config.order_size

        while trade_cursor < len(tape_times) and tape_times[trade_cursor] <= quote_time:
            trade_cursor += 1

        while trade_cursor < len(tape_times) and tape_times[trade_cursor] < next_time:
            trade_price = tape_prices[trade_cursor]
            raw_volume = tape_volumes[trade_cursor]
            trade_time = tape_times[trade_cursor]
            trade_cursor += 1

            volume = _floor_lot(
                min(int(raw_volume * config.execution_fraction), config.order_size),
                config.lot_size,
            )
            if volume <= 0:
                continue

            if trade_price < bid:
                max_buy = config.max_inventory - position
                fill_vol = _floor_lot(min(volume, bid_remaining, max_buy), config.lot_size)
                if fill_vol <= 0:
                    continue
                side, price = "buy", bid
                bid_remaining -= fill_vol
                position += fill_vol
                fee = price * fill_vol * config.fee_rate
                cash -= price * fill_vol + fee
            elif trade_price > ask:
                fill_vol = _floor_lot(min(volume, ask_remaining, position), config.lot_size)
                if fill_vol <= 0:
                    continue
                side, price = "sell", ask
                ask_remaining -= fill_vol
                position -= fill_vol
                fee = price * fill_vol * config.fee_rate
                cash += price * fill_vol - fee
            else:
                continue

            peak_inventory = max(peak_inventory, position)
            total_fees += fee
            fills.append(
                {
                    "timestamp": trade_time,
                    "side": side,
                    "price": price,
                    "volume": fill_vol,
                    "fee": fee,
                    "trade_price": trade_price,
                    "inventory_after": position,
                }
            )

    final_mid = float(book.iloc[-1]["mid"])
    final_equity = cash + position * final_mid
    fills_frame = pd.DataFrame(
        fills,
        columns=[
            "timestamp",
            "side",
            "price",
            "volume",
            "fee",
            "trade_price",
            "inventory_after",
        ],
    )
    quotes_frame = pd.DataFrame(quotes)
    summary = {
        "net_pnl": final_equity,
        "cash": cash,
        "ending_inventory": position,
        "final_mid": final_mid,
        "fees": total_fees,
        "fill_count": len(fills),
        "buy_fills": sum(fill["side"] == "buy" for fill in fills),
        "sell_fills": sum(fill["side"] == "sell" for fill in fills),
        "max_inventory": peak_inventory,
        "skipped_crossed_quotes": skipped_crossed_quotes,
        "config": asdict(config),
    }
    return quotes_frame, fills_frame, summary


def fetch_finpy_data(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    jalali_date: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch order-book and trade histories using finpy-tse."""
    try:
        import finpy_tse as fpy
    except ImportError as error:
        raise RuntimeError(
            "finpy-tse is required for data downloads; install requirements.txt"
        ) from error

    order_book = fpy.Get_IntradayOB_History(
        stock=symbol,
        start_date=start_date,
        end_date=end_date,
        jalali_date=jalali_date,
        combined_datatime=True,
        show_progress=False,
    )
    trades = fpy.Get_IntradayTrades_History(
        stock=symbol,
        start_date=start_date,
        end_date=end_date,
        jalali_date=jalali_date,
        combined_datatime=True,
        show_progress=False,
    )
    if order_book is None or trades is None:
        raise RuntimeError(
            "finpy-tse returned no history; check the symbol, dates, "
            "and data availability"
        )
    return order_book, trades


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", required=True, help="TSE symbol, e.g. فولاد")
    parser.add_argument("--start-date", required=True, help="Date: YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="Date: YYYY-MM-DD")
    parser.add_argument("--gregorian", action="store_true", help="Treat dates as Gregorian")
    parser.add_argument("--tick-size", type=float, default=1.0)
    parser.add_argument("--order-size", type=int, default=100)
    parser.add_argument("--max-inventory", type=int, default=1_000)
    parser.add_argument("--lot-size", type=int, default=1)
    parser.add_argument("--execution-fraction", type=float, default=0.1)
    parser.add_argument("--volatility-lookback", type=int, default=20)
    parser.add_argument("--inventory-skew", type=float, default=0.5)
    parser.add_argument("--fee-rate", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    config = MarketMakerConfig(
        tick_size=args.tick_size,
        order_size=args.order_size,
        max_inventory=args.max_inventory,
        lot_size=args.lot_size,
        execution_fraction=args.execution_fraction,
        volatility_lookback=args.volatility_lookback,
        inventory_skew=args.inventory_skew,
        fee_rate=args.fee_rate,
    )
    order_book, trades = fetch_finpy_data(
        args.symbol,
        args.start_date,
        args.end_date,
        jalali_date=not args.gregorian,
    )
    quotes, fills, summary = backtest_market_making(order_book, trades, config)

    args.output.mkdir(parents=True, exist_ok=True)
    quotes.to_csv(args.output / "quotes.csv", index=False)
    fills.to_csv(args.output / "fills.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

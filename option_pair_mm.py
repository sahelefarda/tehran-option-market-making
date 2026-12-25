"""Delta-neutral call/put pair market-making backtest for Tehran options."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from heston_model import HestonParams, heston_price_delta
from options_mm import OptionContract, black_scholes_price_delta
from tehran_mm import normalize_order_book, normalize_trades


@dataclass(frozen=True)
class OptionPairConfig:
    risk_free_rate: float
    call_tick_size: float
    put_tick_size: float
    call_multiplier: int
    put_multiplier: int
    buy_fee_rate: float
    sell_fee_rate: float
    heston_params: HestonParams | None = None
    annual_volatility: float = 0.3
    call_order_size: int = 1
    put_order_size: int = 1
    max_inventory: int = 10
    call_lot_size: int = 1
    put_lot_size: int = 1
    min_half_spread_ticks: int = 1
    volatility_spread_multiplier: float = 0.1
    inventory_skew: float = 0.5
    execution_fraction: float = 0.1
    dividend_yield: float = 0.0
    allow_short_pairs: bool = False

    def __post_init__(self) -> None:
        if self.heston_params is None and self.annual_volatility <= 0:
            raise ValueError("annual_volatility must be positive when heston_params is None")
        if self.call_tick_size <= 0 or self.put_tick_size <= 0:
            raise ValueError("option tick sizes must be positive")
        if min(
            self.call_multiplier,
            self.put_multiplier,
            self.call_order_size,
            self.put_order_size,
            self.max_inventory,
            self.call_lot_size,
            self.put_lot_size,
        ) <= 0:
            raise ValueError("multipliers, order sizes, limits, and lots must be positive")
        if self.min_half_spread_ticks < 1:
            raise ValueError("min_half_spread_ticks must be >= 1")
        if self.volatility_spread_multiplier < 0 or self.inventory_skew < 0:
            raise ValueError("spread multiplier and inventory_skew cannot be negative")
        if not 0 <= self.execution_fraction <= 1:
            raise ValueError("execution_fraction must be between 0 and 1")
        if self.buy_fee_rate < 0 or self.sell_fee_rate < 0:
            raise ValueError("buy_fee_rate and sell_fee_rate cannot be negative")


def _floor_tick(price: float, tick_size: float) -> float:
    return round(math.floor(price / tick_size + 1e-12) * tick_size, 8)


def _ceil_tick(price: float, tick_size: float) -> float:
    return round(math.ceil(price / tick_size - 1e-12) * tick_size, 8)


def delta_neutral_put_position(
    call_position: int,
    call_delta: float,
    put_delta: float,
    call_multiplier: int,
    put_multiplier: int,
    put_lot_size: int = 1,
) -> int:
    """Return the nearest put position that offsets the call position's delta."""
    if put_lot_size <= 0:
        raise ValueError("put_lot_size must be positive")
    if abs(put_delta * put_multiplier) < 1e-12:
        raise ValueError("put delta is too close to zero to size a neutral pair")
    target = -call_position * call_delta * call_multiplier / (
        put_delta * put_multiplier
    )
    return int(round(target / put_lot_size) * put_lot_size)


def _pair_order_size(
    side: str,
    call_position: int,
    put_position: int,
    call_delta: float,
    put_delta: float,
    config: OptionPairConfig,
    call_volume: int | None = None,
    put_volume: int | None = None,
) -> tuple[int, int]:
    direction = 1 if side == "buy" else -1
    call_capacity = (
        config.max_inventory - call_position
        if direction > 0
        else (
            config.max_inventory + call_position
            if config.allow_short_pairs
            else call_position
        )
    )
    max_call = min(config.call_order_size, call_capacity)
    if call_volume is not None:
        max_call = min(max_call, call_volume)
    max_call = (max_call // config.call_lot_size) * config.call_lot_size

    min_put_pos = -config.max_inventory if config.allow_short_pairs else 0
    max_put_pos = config.max_inventory

    for call_quantity in range(max_call, 0, -config.call_lot_size):
        new_call_pos = call_position + direction * call_quantity
        target_put_position = delta_neutral_put_position(
            new_call_pos,
            call_delta,
            put_delta,
            config.call_multiplier,
            config.put_multiplier,
            config.put_lot_size,
        )
        if not (min_put_pos <= target_put_position <= max_put_pos):
            continue
        put_quantity = abs(target_put_position - put_position)
        if put_quantity == 0:
            continue
        if put_quantity > config.put_order_size:
            continue
        if put_volume is not None and put_quantity > put_volume:
            continue
        return call_quantity, put_quantity
    return 0, 0


def _trade_crossings(
    tape_times: list[pd.Timestamp],
    tape_prices: list[float],
    tape_volumes: list[float],
    cursor: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    bid: float,
    ask: float,
    execution_fraction: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, int]:
    buy_trade = None
    sell_trade = None
    n = len(tape_times)
    while cursor < n and tape_times[cursor] <= start:
        cursor += 1
    while cursor < n and tape_times[cursor] < end:
        volume = int(tape_volumes[cursor] * execution_fraction)
        price = tape_prices[cursor]
        ts = tape_times[cursor]
        cursor += 1
        if volume <= 0:
            continue
        candidate = {"timestamp": ts, "volume": volume, "price": price}
        if buy_trade is None and price < bid:
            buy_trade = candidate
        if sell_trade is None and price > ask:
            sell_trade = candidate
    return buy_trade, sell_trade, cursor


def backtest_option_pair_market_making(
    call_order_book: pd.DataFrame,
    call_trades: pd.DataFrame,
    put_order_book: pd.DataFrame,
    put_trades: pd.DataFrame,
    underlying_order_book: pd.DataFrame,
    call_contract: OptionContract,
    put_contract: OptionContract,
    config: OptionPairConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Backtest an atomic call/put pair; a leg cannot fill on its own."""
    if call_contract.option_type != "call" or put_contract.option_type != "put":
        raise ValueError("the pair must contain one call and one put")
    if call_contract.underlying_symbol != put_contract.underlying_symbol:
        raise ValueError("call and put must have the same underlying")
    if call_contract.strike != put_contract.strike:
        raise ValueError("call and put must have the same strike")
    if call_contract.expiry != put_contract.expiry:
        raise ValueError("call and put must have the same expiry")
    if call_contract.multiplier != config.call_multiplier:
        raise ValueError("call multiplier must match the call contract")
    if put_contract.multiplier != config.put_multiplier:
        raise ValueError("put multiplier must match the put contract")

    call_book = normalize_order_book(call_order_book)
    put_book = normalize_order_book(put_order_book)
    call_tape = normalize_trades(call_trades)
    put_tape = normalize_trades(put_trades)
    underlying_book = normalize_order_book(underlying_order_book)
    if call_book.empty or put_book.empty or underlying_book.empty:
        raise ValueError("both option books and underlying history must be non-empty")
    if call_tape.empty or put_tape.empty:
        raise ValueError("both option trade tapes must be non-empty")

    underlying_book["mid"] = (
        underlying_book["best_bid"] + underlying_book["best_ask"]
    ) / 2.0
    underlying_times = underlying_book["timestamp"].to_numpy()
    timeline = sorted(set(call_book["timestamp"]) | set(put_book["timestamp"]))
    if len(timeline) < 2:
        raise ValueError("at least two combined option-book timestamps are required")

    call_tape_times = call_tape["timestamp"].tolist()
    call_tape_prices = call_tape["price"].astype(float).tolist()
    call_tape_volumes = call_tape["volume"].astype(float).tolist()

    put_tape_times = put_tape["timestamp"].tolist()
    put_tape_prices = put_tape["price"].astype(float).tolist()
    put_tape_volumes = put_tape["volume"].astype(float).tolist()

    effective_vol = (
        math.sqrt(config.heston_params.v0)
        if config.heston_params is not None
        else config.annual_volatility
    )

    call_position = 0
    put_position = 0
    cash = 0.0
    total_fees = 0.0
    buy_fees = 0.0
    sell_fees = 0.0
    max_abs_delta = 0.0
    skipped_crossed_quotes = 0
    call_cursor = 0
    put_cursor = 0
    call_book_cursor = 0
    put_book_cursor = 0
    current_call_book = None
    current_put_book = None
    quotes: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []

    def value_delta(
        contract: OptionContract, timestamp: pd.Timestamp, spot: float
    ) -> tuple[float, float]:
        days_to_expiry = max((contract.expiry - timestamp.date()).days, 0)
        time_years = days_to_expiry / 365.0
        if config.heston_params is not None:
            return heston_price_delta(
                spot=spot,
                strike=contract.strike,
                time_years=time_years,
                risk_free_rate=config.risk_free_rate,
                params=config.heston_params,
                option_type=contract.option_type,
                dividend_yield=config.dividend_yield,
            )
        return black_scholes_price_delta(
            spot=spot,
            strike=contract.strike,
            time_years=time_years,
            risk_free_rate=config.risk_free_rate,
            volatility=config.annual_volatility,
            option_type=contract.option_type,
            dividend_yield=config.dividend_yield,
        )

    for index, timestamp in enumerate(timeline[:-1]):
        timestamp = pd.Timestamp(timestamp)
        next_timestamp = pd.Timestamp(timeline[index + 1])
        while (
            call_book_cursor < len(call_book)
            and call_book.iloc[call_book_cursor]["timestamp"] <= timestamp
        ):
            current_call_book = call_book.iloc[call_book_cursor]
            call_book_cursor += 1
        while (
            put_book_cursor < len(put_book)
            and put_book.iloc[put_book_cursor]["timestamp"] <= timestamp
        ):
            current_put_book = put_book.iloc[put_book_cursor]
            put_book_cursor += 1
        if current_call_book is None or current_put_book is None:
            continue

        spot_index = (
            underlying_times.searchsorted(timestamp.to_datetime64(), side="right") - 1
        )
        if spot_index < 0:
            raise ValueError(
                "underlying history must begin at or before the first paired quote"
            )
        spot = float(underlying_book.iloc[spot_index]["mid"])
        call_fair, call_delta = value_delta(call_contract, timestamp, spot)
        put_fair, put_delta = value_delta(put_contract, timestamp, spot)
        if abs(call_delta) < 1e-12 or abs(put_delta) < 1e-12:
            continue

        net_delta = (
            call_position * call_delta * config.call_multiplier
            + put_position * put_delta * config.put_multiplier
        )
        max_abs_delta = max(max_abs_delta, abs(net_delta))

        call_half_spread = max(
            config.call_tick_size * config.min_half_spread_ticks,
            abs(call_delta)
            * spot
            * effective_vol
            * math.sqrt(1.0 / 252.0)
            * config.volatility_spread_multiplier,
        )
        put_half_spread = max(
            config.put_tick_size * config.min_half_spread_ticks,
            abs(put_delta)
            * spot
            * effective_vol
            * math.sqrt(1.0 / 252.0)
            * config.volatility_spread_multiplier,
        )
        delta_scale = max(
            config.max_inventory
            * max(config.call_multiplier, config.put_multiplier),
            1,
        )
        call_center = call_fair - (
            config.inventory_skew
            * net_delta
            / delta_scale
            * math.copysign(1.0, call_delta)
            * call_half_spread
        )
        put_center = put_fair - (
            config.inventory_skew
            * net_delta
            / delta_scale
            * math.copysign(1.0, put_delta)
            * put_half_spread
        )
        call_bid = _floor_tick(call_center - call_half_spread, config.call_tick_size)
        call_ask = _ceil_tick(call_center + call_half_spread, config.call_tick_size)
        put_bid = _floor_tick(put_center - put_half_spread, config.put_tick_size)
        put_ask = _ceil_tick(put_center + put_half_spread, config.put_tick_size)

        call_bid = min(
            call_bid, float(current_call_book["best_ask"]) - config.call_tick_size
        )
        call_ask = max(
            call_ask, float(current_call_book["best_bid"]) + config.call_tick_size
        )
        put_bid = min(
            put_bid, float(current_put_book["best_ask"]) - config.put_tick_size
        )
        put_ask = max(
            put_ask, float(current_put_book["best_bid"]) + config.put_tick_size
        )
        if pd.notna(current_call_book["lower_limit"]):
            call_bid = max(call_bid, float(current_call_book["lower_limit"]))
        if pd.notna(current_call_book["upper_limit"]):
            call_ask = min(call_ask, float(current_call_book["upper_limit"]))
        if pd.notna(current_put_book["lower_limit"]):
            put_bid = max(put_bid, float(current_put_book["lower_limit"]))
        if pd.notna(current_put_book["upper_limit"]):
            put_ask = min(put_ask, float(current_put_book["upper_limit"]))
        if min(call_bid, put_bid) <= 0 or call_ask <= call_bid or put_ask <= put_bid:
            skipped_crossed_quotes += 1
            continue

        call_bid_size, put_bid_size = _pair_order_size(
            "buy", call_position, put_position, call_delta, put_delta, config
        )
        call_ask_size, put_ask_size = _pair_order_size(
            "sell", call_position, put_position, call_delta, put_delta, config
        )
        target_put = delta_neutral_put_position(
            call_position,
            call_delta,
            put_delta,
            config.call_multiplier,
            config.put_multiplier,
            config.put_lot_size,
        )
        quotes.append(
            {
                "timestamp": timestamp,
                "spot": spot,
                "call_fair_value": call_fair,
                "put_fair_value": put_fair,
                "call_delta": call_delta,
                "put_delta": put_delta,
                "call_bid": call_bid,
                "call_ask": call_ask,
                "put_bid": put_bid,
                "put_ask": put_ask,
                "call_bid_size": call_bid_size,
                "put_bid_size": put_bid_size,
                "call_ask_size": call_ask_size,
                "put_ask_size": put_ask_size,
                "call_inventory": call_position,
                "put_inventory": put_position,
                "target_put_inventory": target_put,
                "net_delta": net_delta,
            }
        )

        call_buy, call_sell, call_cursor = _trade_crossings(
            call_tape_times,
            call_tape_prices,
            call_tape_volumes,
            call_cursor,
            timestamp,
            next_timestamp,
            call_bid,
            call_ask,
            config.execution_fraction,
        )
        put_buy, put_sell, put_cursor = _trade_crossings(
            put_tape_times,
            put_tape_prices,
            put_tape_volumes,
            put_cursor,
            timestamp,
            next_timestamp,
            put_bid,
            put_ask,
            config.execution_fraction,
        )
        candidates = []
        if call_buy is not None and put_buy is not None:
            candidates.append(
                (max(call_buy["timestamp"], put_buy["timestamp"]), "buy", call_buy, put_buy)
            )
        if call_sell is not None and put_sell is not None:
            candidates.append(
                (max(call_sell["timestamp"], put_sell["timestamp"]), "sell", call_sell, put_sell)
            )
        if not candidates:
            continue

        fill_time, side, call_trade, put_trade = min(
            candidates, key=lambda candidate: candidate[0]
        )
        call_quantity, put_quantity = _pair_order_size(
            side,
            call_position,
            put_position,
            call_delta,
            put_delta,
            config,
            call_volume=call_trade["volume"],
            put_volume=put_trade["volume"],
        )
        if not call_quantity or not put_quantity:
            continue

        is_buy = side == "buy"
        call_price = call_bid if is_buy else call_ask
        put_price = put_bid if is_buy else put_ask
        call_notional = call_price * call_quantity * config.call_multiplier
        put_notional = put_price * put_quantity * config.put_multiplier
        fee_rate = config.buy_fee_rate if is_buy else config.sell_fee_rate
        call_fee = call_notional * fee_rate
        put_fee = put_notional * fee_rate
        fee = call_fee + put_fee

        new_call_pos = call_position + (call_quantity if is_buy else -call_quantity)
        target_put_after = delta_neutral_put_position(
            new_call_pos,
            call_delta,
            put_delta,
            config.call_multiplier,
            config.put_multiplier,
            config.put_lot_size,
        )
        put_delta_step = target_put_after - put_position
        cash += (
            -call_notional - put_notional - fee
            if is_buy
            else call_notional + put_notional - fee
        )
        call_position = new_call_pos
        put_position += put_delta_step
        total_fees += fee
        if is_buy:
            buy_fees += fee
        else:
            sell_fees += fee

        updated_delta = (
            call_position * call_delta * config.call_multiplier
            + put_position * put_delta * config.put_multiplier
        )
        max_abs_delta = max(max_abs_delta, abs(updated_delta))
        fills.append(
            {
                "timestamp": fill_time,
                "side": side,
                "call_price": call_price,
                "call_contracts": call_quantity,
                "call_trade_time": call_trade["timestamp"],
                "call_fee": call_fee,
                "put_price": put_price,
                "put_contracts": put_quantity,
                "put_trade_time": put_trade["timestamp"],
                "put_fee": put_fee,
                "fee": fee,
                "call_inventory_after": call_position,
                "put_inventory_after": put_position,
                "net_delta_after": updated_delta,
            }
        )

    final_timestamp = pd.Timestamp(timeline[-1])
    spot_index = (
        underlying_times.searchsorted(final_timestamp.to_datetime64(), side="right") - 1
    )
    if spot_index < 0:
        raise ValueError("underlying history does not cover the option history")
    final_spot = float(underlying_book.iloc[spot_index]["mid"])
    final_call_value, final_call_delta = value_delta(
        call_contract, final_timestamp, final_spot
    )
    final_put_value, final_put_delta = value_delta(
        put_contract, final_timestamp, final_spot
    )
    final_delta = (
        call_position * final_call_delta * config.call_multiplier
        + put_position * final_put_delta * config.put_multiplier
    )
    final_target_put = None
    if abs(final_put_delta * config.put_multiplier) >= 1e-12:
        final_target_put = delta_neutral_put_position(
            call_position,
            final_call_delta,
            final_put_delta,
            config.call_multiplier,
            config.put_multiplier,
            config.put_lot_size,
        )
    final_pnl = cash + (
        call_position * final_call_value * config.call_multiplier
        + put_position * final_put_value * config.put_multiplier
    )
    summary = {
        "pricing_model": "heston" if config.heston_params is not None else "black_scholes",
        "net_pnl": final_pnl,
        "cash": cash,
        "call_inventory": call_position,
        "put_inventory": put_position,
        "target_put_inventory": final_target_put,
        "final_net_delta": final_delta,
        "max_abs_net_delta": max(max_abs_delta, abs(final_delta)),
        "final_spot": final_spot,
        "final_call_fair_value": final_call_value,
        "final_put_fair_value": final_put_value,
        "fees": total_fees,
        "buy_fees": buy_fees,
        "sell_fees": sell_fees,
        "paired_fill_count": len(fills),
        "skipped_crossed_quotes": skipped_crossed_quotes,
        "call_contract": {
            **asdict(call_contract),
            "expiry": call_contract.expiry.isoformat(),
        },
        "put_contract": {
            **asdict(put_contract),
            "expiry": put_contract.expiry.isoformat(),
        },
        "config": asdict(config),
    }
    return (
        pd.DataFrame(quotes),
        pd.DataFrame(
            fills,
            columns=[
                "timestamp",
                "side",
                "call_price",
                "call_contracts",
                "call_trade_time",
                "call_fee",
                "put_price",
                "put_contracts",
                "put_trade_time",
                "put_fee",
                "fee",
                "call_inventory_after",
                "put_inventory_after",
                "net_delta_after",
            ],
        ),
        summary,
    )


def fetch_finpy_option_pair_data(
    call_symbol: str,
    put_symbol: str,
    underlying_symbol: str,
    start_date: str,
    end_date: str,
    *,
    jalali_date: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch both option books/tapes and the underlying book by ticker."""
    try:
        import finpy_tse as fpy
    except ImportError as error:
        raise RuntimeError(
            "finpy-tse is required for downloads; install requirements.txt"
        ) from error

    def fetch(symbol: str, trades: bool = False) -> pd.DataFrame:
        function = (
            fpy.Get_IntradayTrades_History if trades else fpy.Get_IntradayOB_History
        )
        result = function(
            stock=symbol,
            start_date=start_date,
            end_date=end_date,
            jalali_date=jalali_date,
            combined_datatime=True,
            show_progress=False,
        )
        if result is None:
            kind = "trade" if trades else "order-book"
            raise RuntimeError(
                f"finpy-tse returned no {kind} history for {symbol!r}; "
                "check ticker resolution or provide data frames directly"
            )
        return result

    return (
        fetch(call_symbol),
        fetch(call_symbol, trades=True),
        fetch(put_symbol),
        fetch(put_symbol, trades=True),
        fetch(underlying_symbol),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-symbol", required=True)
    parser.add_argument("--put-symbol", required=True)
    parser.add_argument("--underlying-symbol", required=True)
    parser.add_argument("--strike", type=float, required=True)
    parser.add_argument("--expiry", required=True, help="Gregorian date: YYYY-MM-DD")
    parser.add_argument("--multiplier", type=int, required=True)
    parser.add_argument("--start-date", required=True, help="Jalali date: YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, help="Jalali date: YYYY-MM-DD")
    parser.add_argument("--gregorian", action="store_true", help="Treat dates as Gregorian")
    parser.add_argument("--pricing-model", choices=("heston", "bs"), default="heston")
    parser.add_argument("--volatility", type=float, default=0.35, help="BS fallback vol")
    parser.add_argument("--heston-v0", type=float, default=0.12)
    parser.add_argument("--heston-kappa", type=float, default=2.0)
    parser.add_argument("--heston-theta", type=float, default=0.12)
    parser.add_argument("--heston-sigma", type=float, default=0.5)
    parser.add_argument("--heston-rho", type=float, default=-0.6)
    parser.add_argument("--risk-free-rate", type=float, required=True, help="Annual decimal")
    parser.add_argument("--dividend-yield", type=float, default=0.0)
    parser.add_argument("--call-tick-size", type=float, required=True)
    parser.add_argument("--put-tick-size", type=float, required=True)
    parser.add_argument("--call-order-size", type=int, default=1)
    parser.add_argument("--put-order-size", type=int, default=1)
    parser.add_argument("--max-inventory", type=int, default=10)
    parser.add_argument("--call-lot-size", type=int, default=1)
    parser.add_argument("--put-lot-size", type=int, default=1)
    parser.add_argument("--allow-short-pairs", action="store_true")
    parser.add_argument("--buy-fee-rate", type=float, required=True)
    parser.add_argument("--sell-fee-rate", type=float, required=True)
    parser.add_argument("--output", type=Path, default=Path("pair-results"))
    args = parser.parse_args()

    expiry = date.fromisoformat(args.expiry)
    call = OptionContract(
        args.call_symbol,
        args.underlying_symbol,
        "call",
        args.strike,
        expiry,
        args.multiplier,
    )
    put = OptionContract(
        args.put_symbol,
        args.underlying_symbol,
        "put",
        args.strike,
        expiry,
        args.multiplier,
    )
    heston_params = (
        HestonParams(
            v0=args.heston_v0,
            kappa=args.heston_kappa,
            theta=args.heston_theta,
            sigma=args.heston_sigma,
            rho=args.heston_rho,
        )
        if args.pricing_model == "heston"
        else None
    )
    config = OptionPairConfig(
        risk_free_rate=args.risk_free_rate,
        call_tick_size=args.call_tick_size,
        put_tick_size=args.put_tick_size,
        call_multiplier=args.multiplier,
        put_multiplier=args.multiplier,
        buy_fee_rate=args.buy_fee_rate,
        sell_fee_rate=args.sell_fee_rate,
        heston_params=heston_params,
        annual_volatility=args.volatility,
        call_order_size=args.call_order_size,
        put_order_size=args.put_order_size,
        max_inventory=args.max_inventory,
        call_lot_size=args.call_lot_size,
        put_lot_size=args.put_lot_size,
        allow_short_pairs=args.allow_short_pairs,
        dividend_yield=args.dividend_yield,
    )
    data = fetch_finpy_option_pair_data(
        args.call_symbol,
        args.put_symbol,
        args.underlying_symbol,
        args.start_date,
        args.end_date,
        jalali_date=not args.gregorian,
    )
    quotes, fills, summary = backtest_option_pair_market_making(
        *data, call, put, config
    )
    args.output.mkdir(parents=True, exist_ok=True)
    quotes.to_csv(args.output / "pair_quotes.csv", index=False)
    fills.to_csv(args.output / "paired_fills.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

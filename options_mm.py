"""Research option market-making with Heston valuation (and BS fallback) and delta hedging."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from heston_model import HestonParams, heston_price_delta
from tehran_mm import normalize_order_book, normalize_trades


@dataclass(frozen=True)
class OptionContract:
    symbol: str
    underlying_symbol: str
    option_type: str
    strike: float
    expiry: date
    multiplier: int

    def __post_init__(self) -> None:
        option_type = self.option_type.lower()
        if option_type not in {"call", "put"}:
            raise ValueError("option_type must be 'call' or 'put'")
        object.__setattr__(self, "option_type", option_type)
        if self.strike <= 0 or self.multiplier <= 0:
            raise ValueError("strike and multiplier must be positive")
        if isinstance(self.expiry, datetime):
            object.__setattr__(self, "expiry", self.expiry.date())
        elif isinstance(self.expiry, str):
            try:
                object.__setattr__(self, "expiry", date.fromisoformat(self.expiry))
            except ValueError as error:
                raise ValueError("expiry must be an ISO date (YYYY-MM-DD)") from error


@dataclass(frozen=True)
class OptionMarketMakerConfig:
    risk_free_rate: float
    heston_params: HestonParams | None = None
    annual_volatility: float = 0.3
    dividend_yield: float = 0.0
    option_tick_size: float = 1.0
    order_size: int = 1
    max_inventory: int = 10
    option_lot_size: int = 1
    hedge_lot_size: int = 1
    min_half_spread_ticks: int = 1
    volatility_spread_multiplier: float = 0.1
    inventory_skew: float = 0.5
    execution_fraction: float = 0.1
    fee_rate: float = 0.0
    allow_short_options: bool = False
    allow_short_hedge: bool = False

    def __post_init__(self) -> None:
        if self.heston_params is None and self.annual_volatility <= 0:
            raise ValueError("annual_volatility must be positive when heston_params is None")
        if self.option_tick_size <= 0:
            raise ValueError("option_tick_size must be positive")
        if min(
            self.order_size,
            self.max_inventory,
            self.option_lot_size,
            self.hedge_lot_size,
        ) <= 0:
            raise ValueError("order sizes, inventory limit, and lot sizes must be positive")
        if self.min_half_spread_ticks < 1:
            raise ValueError("min_half_spread_ticks must be >= 1")
        if self.volatility_spread_multiplier < 0 or self.inventory_skew < 0:
            raise ValueError("spread multiplier and inventory_skew cannot be negative")
        if not 0 <= self.execution_fraction <= 1:
            raise ValueError("execution_fraction must be between 0 and 1")
        if self.fee_rate < 0:
            raise ValueError("fee_rate cannot be negative")


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def black_scholes_price_delta(
    spot: float,
    strike: float,
    time_years: float,
    risk_free_rate: float,
    volatility: float,
    option_type: str,
    dividend_yield: float = 0.0,
) -> tuple[float, float]:
    """Return European option value and spot delta under Black-Scholes (fallback)."""
    if spot <= 0 or strike <= 0 or volatility <= 0:
        raise ValueError("spot, strike, and volatility must be positive")
    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")
    if time_years <= 0:
        if option_type == "call":
            return max(spot - strike, 0.0), float(spot > strike) + 0.5 * float(spot == strike)
        return max(strike - spot, 0.0), -float(spot < strike) - 0.5 * float(spot == strike)

    root_time = math.sqrt(time_years)
    d1 = (
        math.log(spot / strike)
        + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * time_years
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time
    disc_q = math.exp(-dividend_yield * time_years)
    disc_r = math.exp(-risk_free_rate * time_years)
    if option_type == "call":
        price = spot * disc_q * _normal_cdf(d1) - strike * disc_r * _normal_cdf(d2)
        delta = disc_q * _normal_cdf(d1)
    else:
        price = strike * disc_r * _normal_cdf(-d2) - spot * disc_q * _normal_cdf(-d1)
        delta = disc_q * (_normal_cdf(d1) - 1.0)
    return max(price, 0.0), delta


def _floor_tick(price: float, tick_size: float) -> float:
    return round(math.floor(price / tick_size + 1e-12) * tick_size, 8)


def _ceil_tick(price: float, tick_size: float) -> float:
    return round(math.ceil(price / tick_size - 1e-12) * tick_size, 8)


def _floor_lot(volume: int, lot_size: int) -> int:
    if volume <= 0:
        return 0
    return (volume // lot_size) * lot_size


def _years_to_expiry(timestamp: pd.Timestamp, expiry: date) -> float:
    days = max((expiry - timestamp.date()).days, 0)
    return days / 365.0


def backtest_option_market_making(
    option_order_book: pd.DataFrame,
    option_trades: pd.DataFrame,
    underlying_order_book: pd.DataFrame,
    contract: OptionContract,
    config: OptionMarketMakerConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Replay an option market, hedge its delta using the underlying best quotes."""
    option_book = normalize_order_book(option_order_book)
    option_tape = normalize_trades(option_trades)
    underlying_book = normalize_order_book(underlying_order_book)
    if len(option_book) < 2:
        raise ValueError("at least two valid option order-book snapshots are required")
    if underlying_book.empty:
        raise ValueError("at least one valid underlying order-book snapshot is required")
    if option_tape.empty:
        raise ValueError("at least one valid option trade is required")

    underlying_book["mid"] = (
        underlying_book["best_bid"] + underlying_book["best_ask"]
    ) / 2.0
    underlying_times = underlying_book["timestamp"].to_numpy()
    option_spots: list[float] = []
    option_hedge_rows: list[pd.Series] = []
    for timestamp in option_book["timestamp"]:
        spot_index = underlying_times.searchsorted(timestamp.to_datetime64(), side="right") - 1
        if spot_index < 0:
            raise ValueError(
                "underlying history must begin at or before the first option quote"
            )
        spot_row = underlying_book.iloc[spot_index]
        option_spots.append(float(spot_row["mid"]))
        option_hedge_rows.append(spot_row)

    position = 0
    hedge_shares = 0
    cash = 0.0
    total_fees = 0.0
    peak_inventory = 0
    skipped_crossed_quotes = 0
    option_trade_cursor = 0
    quotes: list[dict[str, Any]] = []
    fills: list[dict[str, Any]] = []
    hedges: list[dict[str, Any]] = []

    tape_times = option_tape["timestamp"].tolist()
    tape_prices = option_tape["price"].astype(float).tolist()
    tape_volumes = option_tape["volume"].astype(float).tolist()

    effective_vol = (
        math.sqrt(config.heston_params.v0)
        if config.heston_params is not None
        else config.annual_volatility
    )

    def rebalance_hedge(
        timestamp: pd.Timestamp,
        option_position: int,
        delta: float,
        hedge_row: pd.Series,
    ) -> None:
        nonlocal hedge_shares, cash, total_fees
        net_option_delta = option_position * delta * contract.multiplier
        hedge_target = round(-net_option_delta / config.hedge_lot_size) * (
            config.hedge_lot_size
        )
        if not config.allow_short_hedge:
            hedge_target = max(0, hedge_target)
        hedge_change = hedge_target - hedge_shares
        if not hedge_change:
            return

        buy_hedge = hedge_change > 0
        hedge_price = float(
            hedge_row["best_ask"] if buy_hedge else hedge_row["best_bid"]
        )
        available = int(hedge_row["ask_size"] if buy_hedge else hedge_row["bid_size"])
        hedge_quantity = _floor_lot(min(abs(hedge_change), available), config.hedge_lot_size)
        if not hedge_quantity:
            return

        signed_quantity = hedge_quantity if buy_hedge else -hedge_quantity
        fee = hedge_price * hedge_quantity * config.fee_rate
        cash += (
            -hedge_price * hedge_quantity - fee
            if buy_hedge
            else hedge_price * hedge_quantity - fee
        )
        hedge_shares += signed_quantity
        total_fees += fee
        hedges.append(
            {
                "timestamp": timestamp,
                "side": "buy" if buy_hedge else "sell",
                "price": hedge_price,
                "shares": hedge_quantity,
                "fee": fee,
                "hedge_shares_after": hedge_shares,
            }
        )

    def option_value_delta(timestamp: pd.Timestamp, spot: float) -> tuple[float, float]:
        time_years = _years_to_expiry(timestamp, contract.expiry)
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

    for index in range(len(option_book) - 1):
        row = option_book.iloc[index]
        timestamp = row["timestamp"]
        spot = option_spots[index]
        fair_value, delta = option_value_delta(timestamp, spot)
        net_option_delta = position * delta * contract.multiplier
        hedge_row = option_hedge_rows[index]
        rebalance_hedge(timestamp, position, delta, hedge_row)

        half_spread = max(
            config.option_tick_size * config.min_half_spread_ticks,
            abs(delta)
            * spot
            * effective_vol
            * math.sqrt(1.0 / 252.0)
            * config.volatility_spread_multiplier,
        )
        skew_ratio = min(max(position / config.max_inventory, -1.0), 1.0)
        center = fair_value - (
            config.inventory_skew * skew_ratio * half_spread
        )
        bid = _floor_tick(center - half_spread, config.option_tick_size)
        ask = _ceil_tick(center + half_spread, config.option_tick_size)
        bid = min(bid, float(row["best_ask"]) - config.option_tick_size)
        ask = max(ask, float(row["best_bid"]) + config.option_tick_size)
        if pd.notna(row["lower_limit"]):
            bid = max(bid, float(row["lower_limit"]))
        if pd.notna(row["upper_limit"]):
            ask = min(ask, float(row["upper_limit"]))
        if bid <= 0 or ask <= bid:
            skipped_crossed_quotes += 1
            continue

        quotes.append(
            {
                "timestamp": timestamp,
                "spot": spot,
                "fair_value": fair_value,
                "delta": delta,
                "bid": bid,
                "ask": ask,
                "option_inventory": position,
                "hedge_shares": hedge_shares,
                "residual_delta": net_option_delta + hedge_shares,
            }
        )
        bid_remaining = config.order_size
        ask_remaining = config.order_size
        while option_trade_cursor < len(tape_times) and tape_times[option_trade_cursor] <= timestamp:
            option_trade_cursor += 1
        next_timestamp = option_book.iloc[index + 1]["timestamp"]
        while (
            option_trade_cursor < len(tape_times)
            and tape_times[option_trade_cursor] < next_timestamp
        ):
            trade_price = tape_prices[option_trade_cursor]
            raw_volume = tape_volumes[option_trade_cursor]
            trade_time = tape_times[option_trade_cursor]
            option_trade_cursor += 1

            volume = _floor_lot(
                min(int(raw_volume * config.execution_fraction), config.order_size),
                config.option_lot_size,
            )
            if volume <= 0:
                continue

            if trade_price < bid:
                fill_vol = _floor_lot(
                    min(volume, bid_remaining, config.max_inventory - position),
                    config.option_lot_size,
                )
                if fill_vol <= 0:
                    continue
                side, price = "buy", bid
                bid_remaining -= fill_vol
                position += fill_vol
                notional = price * fill_vol * contract.multiplier
                fee = notional * config.fee_rate
                cash -= notional + fee
            elif trade_price > ask:
                sell_capacity = (
                    config.max_inventory + position
                    if config.allow_short_options
                    else position
                )
                fill_vol = _floor_lot(
                    min(volume, ask_remaining, sell_capacity),
                    config.option_lot_size,
                )
                if fill_vol <= 0:
                    continue
                side, price = "sell", ask
                ask_remaining -= fill_vol
                position -= fill_vol
                notional = price * fill_vol * contract.multiplier
                fee = notional * config.fee_rate
                cash += notional - fee
            else:
                continue

            peak_inventory = max(peak_inventory, abs(position))
            total_fees += fee
            fills.append(
                {
                    "timestamp": trade_time,
                    "side": side,
                    "price": price,
                    "contracts": fill_vol,
                    "fee": fee,
                    "trade_price": trade_price,
                    "inventory_after": position,
                }
            )

    last_index = len(option_book) - 1
    last_time = option_book.iloc[last_index]["timestamp"]
    last_spot = option_spots[last_index]
    final_option_value, final_delta = option_value_delta(last_time, last_spot)
    final_hedge_row = option_hedge_rows[last_index]
    rebalance_hedge(last_time, position, final_delta, final_hedge_row)
    final_underlying_mid = float(final_hedge_row["mid"])
    final_pnl = (
        cash
        + position * final_option_value * contract.multiplier
        + hedge_shares * final_underlying_mid
    )
    summary = {
        "pricing_model": "heston" if config.heston_params is not None else "black_scholes",
        "net_pnl": final_pnl,
        "cash": cash,
        "option_inventory": position,
        "hedge_shares": hedge_shares,
        "final_option_fair_value": final_option_value,
        "final_underlying_mid": final_underlying_mid,
        "final_residual_delta": (
            position * final_delta * contract.multiplier + hedge_shares
        ),
        "fees": total_fees,
        "fill_count": len(fills),
        "hedge_count": len(hedges),
        "max_abs_option_inventory": peak_inventory,
        "skipped_crossed_quotes": skipped_crossed_quotes,
        "contract": {
            **asdict(contract),
            "expiry": contract.expiry.isoformat(),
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
                "price",
                "contracts",
                "fee",
                "trade_price",
                "inventory_after",
            ],
        ),
        pd.DataFrame(
            hedges,
            columns=[
                "timestamp",
                "side",
                "price",
                "shares",
                "fee",
                "hedge_shares_after",
            ],
        ),
        summary,
    )


def fetch_finpy_option_data(
    option_symbol: str,
    underlying_symbol: str,
    start_date: str,
    end_date: str,
    *,
    jalali_date: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch histories by ticker; the contract metadata must be supplied separately."""
    try:
        import finpy_tse as fpy
    except ImportError as error:
        raise RuntimeError(
            "finpy-tse is required for data downloads; install requirements.txt"
        ) from error

    def order_book(symbol: str) -> pd.DataFrame:
        result = fpy.Get_IntradayOB_History(
            stock=symbol,
            start_date=start_date,
            end_date=end_date,
            jalali_date=jalali_date,
            combined_datatime=True,
            show_progress=False,
        )
        if result is None:
            raise RuntimeError(
                f"finpy-tse returned no order-book history for {symbol!r}; "
                "check ticker resolution or provide the data frames directly"
            )
        return result

    option_book = order_book(option_symbol)
    underlying_book = order_book(underlying_symbol)
    option_trades = fpy.Get_IntradayTrades_History(
        stock=option_symbol,
        start_date=start_date,
        end_date=end_date,
        jalali_date=jalali_date,
        combined_datatime=True,
        show_progress=False,
    )
    if option_trades is None:
        raise RuntimeError(
            f"finpy-tse returned no trade history for {option_symbol!r}; "
            "check ticker resolution or provide the data frame directly"
        )
    return option_book, option_trades, underlying_book


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--option-symbol", required=True)
    parser.add_argument("--underlying-symbol", required=True)
    parser.add_argument("--option-type", choices=("call", "put"), required=True)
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
    parser.add_argument("--option-tick-size", type=float, required=True)
    parser.add_argument("--max-inventory", type=int, default=10)
    parser.add_argument("--allow-short-options", action="store_true")
    parser.add_argument("--allow-short-hedge", action="store_true")
    parser.add_argument("--fee-rate", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("option-results"))
    args = parser.parse_args()

    contract = OptionContract(
        symbol=args.option_symbol,
        underlying_symbol=args.underlying_symbol,
        option_type=args.option_type,
        strike=args.strike,
        expiry=date.fromisoformat(args.expiry),
        multiplier=args.multiplier,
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
    config = OptionMarketMakerConfig(
        risk_free_rate=args.risk_free_rate,
        heston_params=heston_params,
        annual_volatility=args.volatility,
        dividend_yield=args.dividend_yield,
        option_tick_size=args.option_tick_size,
        max_inventory=args.max_inventory,
        allow_short_options=args.allow_short_options,
        allow_short_hedge=args.allow_short_hedge,
        fee_rate=args.fee_rate,
    )
    option_book, option_trades, underlying_book = fetch_finpy_option_data(
        args.option_symbol,
        args.underlying_symbol,
        args.start_date,
        args.end_date,
        jalali_date=not args.gregorian,
    )
    quotes, fills, hedges, summary = backtest_option_market_making(
        option_book, option_trades, underlying_book, contract, config
    )
    args.output.mkdir(parents=True, exist_ok=True)
    quotes.to_csv(args.output / "quotes.csv", index=False)
    fills.to_csv(args.output / "option_fills.csv", index=False)
    hedges.to_csv(args.output / "underlying_hedges.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

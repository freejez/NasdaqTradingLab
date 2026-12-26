import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import MetaTrader5 as mt5
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "metadata"


def inspect_account():
    account = mt5.account_info()

    if account is None:
        raise RuntimeError(mt5.last_error())

    fields = [
        "company",
        "server",
        "currency",
        "leverage",
        "balance",
        "equity",
        "margin",
        "margin_free",
        "margin_mode",
        "margin_so_mode",
        "margin_so_call",
        "margin_so_so",
        "trade_mode",
        "trade_allowed",
        "trade_expert",
    ]

    return {
        field: getattr(account, field)
        for field in fields
    }


def inspect_symbol(symbol):
    if not mt5.symbol_select(symbol, True):
        raise RuntimeError(
            f"Cannot select {symbol}: {mt5.last_error()}"
        )

    info = mt5.symbol_info(symbol)

    if info is None:
        raise RuntimeError(mt5.last_error())

    return info._asdict()


def inspect_margin(symbol, info):
    tick = mt5.symbol_info_tick(symbol)

    if tick is None:
        raise RuntimeError(mt5.last_error())

    results = []

    volumes = sorted({
        info["volume_min"],
        0.01,
        0.02,
        0.05,
        0.1,
        0.2,
        0.5,
        1.0,
    })

    for volume in volumes:

        if not info["volume_min"] <= volume <= info["volume_max"]:
            continue

        steps = (
            volume - info["volume_min"]
        ) / info["volume_step"]

        if abs(steps - round(steps)) > 1e-6:
            continue

        buy_margin = mt5.order_calc_margin(
            mt5.ORDER_TYPE_BUY,
            symbol,
            volume,
            tick.ask,
        )

        sell_margin = mt5.order_calc_margin(
            mt5.ORDER_TYPE_SELL,
            symbol,
            volume,
            tick.bid,
        )

        profit_1_point = mt5.order_calc_profit(
            mt5.ORDER_TYPE_BUY,
            symbol,
            volume,
            tick.ask,
            tick.ask + 1.0,
        )

        profit_10_points = mt5.order_calc_profit(
            mt5.ORDER_TYPE_BUY,
            symbol,
            volume,
            tick.ask,
            tick.ask + 10.0,
        )

        spread_cost = mt5.order_calc_profit(
            mt5.ORDER_TYPE_BUY,
            symbol,
            volume,
            tick.ask,
            tick.bid,
        )

        results.append({
            "volume": volume,
            "buy_margin": buy_margin,
            "sell_margin": sell_margin,
            "profit_1_index_point": profit_1_point,
            "profit_10_index_points": profit_10_points,
            "spread_cost": spread_cost,
        })

    return results


def inspect_ticks(symbol, days=7):
    now = datetime.now(timezone.utc)

    today = now.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    results = []

    for offset in range(1, days + 1):

        start = today - timedelta(days=offset)
        end = start + timedelta(days=1)

        ticks = mt5.copy_ticks_range(
            symbol,
            start,
            end,
            mt5.COPY_TICKS_ALL,
        )

        result = {
            "date": start.date().isoformat(),
            "tick_count": 0,
        }

        if ticks is None:
            result["error"] = str(mt5.last_error())

        elif len(ticks) > 0:

            # Exclude ticks outside the daily partition.
            ticks = ticks[
                (ticks["time_msc"] >= int(start.timestamp() * 1000))
                & (ticks["time_msc"] < int(end.timestamp() * 1000))
            ]

            result["tick_count"] = len(ticks)

            valid = ticks[
                (ticks["bid"] > 0)
                & (ticks["ask"] >= ticks["bid"])
            ]

            result["valid_quote_count"] = len(valid)

            if len(valid) > 0:

                spreads = valid["ask"] - valid["bid"]

                result.update({
                    "spread_min": float(np.min(spreads)),
                    "spread_mean": float(np.mean(spreads)),
                    "spread_median": float(np.median(spreads)),
                    "spread_p95": float(
                        np.percentile(spreads, 95)
                    ),
                    "spread_max": float(np.max(spreads)),
                    "bid_min": float(np.min(valid["bid"])),
                    "bid_max": float(np.max(valid["bid"])),
                })

        results.append(result)

        print(json.dumps(result, indent=2))

    return results


def inspect_bars(symbol):
    now = datetime.now(timezone.utc)

    timeframes = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "H1": mt5.TIMEFRAME_H1,
        "D1": mt5.TIMEFRAME_D1,
    }

    results = {}

    for name, timeframe in timeframes.items():

        bars = mt5.copy_rates_from(
            symbol,
            timeframe,
            now,
            10000,
        )

        if bars is None or len(bars) == 0:

            results[name] = {
                "count": 0,
                "error": str(mt5.last_error()),
            }

            continue

        results[name] = {
            "count": len(bars),
            "first": datetime.fromtimestamp(
                int(bars[0]["time"]),
                timezone.utc,
            ).isoformat(),
            "last": datetime.fromtimestamp(
                int(bars[-1]["time"]),
                timezone.utc,
            ).isoformat(),
        }

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--symbol", required=True)
    parser.add_argument("--days", type=int, default=7)

    args = parser.parse_args()

    if args.days < 1:
        parser.error("--days must be positive")

    if not mt5.initialize():
        raise RuntimeError(mt5.last_error())

    try:
        account = inspect_account()
        symbol = inspect_symbol(args.symbol)

        print("\n=== ACCOUNT ===")
        print(json.dumps(account, indent=2))

        print("\n=== SYMBOL ===")
        print(json.dumps(symbol, indent=2))

        print("\n=== MARGIN ===")
        margins = inspect_margin(args.symbol, symbol)
        print(json.dumps(margins, indent=2))

        print("\n=== HISTORICAL BARS ===")
        bars = inspect_bars(args.symbol)
        print(json.dumps(bars, indent=2))

        print("\n=== HISTORICAL TICKS ===")
        ticks = inspect_ticks(args.symbol, args.days)

        report = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "account": account,
            "symbol": symbol,
            "margin": margins,
            "bars": bars,
            "ticks": ticks,
        }

        OUTPUT.mkdir(parents=True, exist_ok=True)

        account_type = {
            0: "demo",
            1: "contest",
            2: "live",
        }.get(account["trade_mode"], "unknown")

        filename = OUTPUT / (
            f"{account_type}_{args.symbol}_inspection.json"
        )

        filename.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(f"\nReport saved: {filename}")

    finally:
        mt5.shutdown()


if __name__ == "__main__":
    main()
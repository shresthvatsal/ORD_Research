# ================================================================
# STRATEGY A V2
# DAILY TREND RANKING + ADAPTIVE-INTERVAL ORB ENGINE
#
# Designed for:
#   NSE stocks
#   Daily trend classification
#   Top 10 bullish / Top 10 bearish
#   ORB
#   Adaptive intraday timeframe:
#       1m -> 2m -> 5m -> 15m
#   Missing-data tolerance
#   Local caching
#   Parameter optimization
#   Walk-forward testing
#   Risk-based position sizing
#
# Compatible with:
#   Google Colab
#   Kaggle
#   GitHub Codespaces
#   GitHub Actions
#   Local Python
#
# ================================================================


# ================================================================
# 0. INSTALLATION
# ================================================================

# Run this once in Colab/Kaggle.
#
# !pip install -q yfinance pandas numpy scipy matplotlib openpyxl tqdm


# ================================================================
# 1. IMPORTS
# ================================================================

import os
import json
import time
import math
import pickle
import itertools
import traceback
import warnings

from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from tqdm.auto import tqdm

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)


# ================================================================
# 2. CONFIGURATION
# ================================================================

CONFIG = {

    # ============================================================
    # RESEARCH PERIOD
    # ============================================================

    # Give the engine enough sessions to generate observations.
    "start_date": "2026-07-01",
    "end_date": "2026-08-12",

    # ============================================================
    # CAPITAL
    # ============================================================

    "initial_capital": 200_000,
    "risk_per_trade": 0.5,

    # ============================================================
    # UNIVERSE
    # ============================================================

    # Increase temporarily so we can see whether Top-10 selection
    # is responsible for zero trades.
    "top_n_long": 20,
    "top_n_short": 20,

    # ============================================================
    # DAILY TREND
    # ============================================================

    "daily_ema_lengths": [
        8,
        10,
        13,
        15,
        21,
    ],

    # Diagnostic: require only 1 point.
    "minimum_trend_score": 1,

    # ============================================================
    # ORB
    # ============================================================

    # Start with the standard 5-minute ORB.
    "orb_minutes": [
        5,
    ],

    # ============================================================
    # TRADE WINDOW
    # ============================================================

    # IMPORTANT:
    # Do not start trading at 09:15 if the ORB itself is 5 minutes.
    # Trading begins after the opening range.
    "trade_windows": [
        ("09:20", "10:30"),
        ("09:20", "11:00"),
    ],

    # ============================================================
    # VOLUME
    # ============================================================

    # Temporarily remove the volume restriction.
    # We want to know whether volume is killing all signals.
    "volume_multipliers": [
        1.0,
    ],

    # ============================================================
    # TARGET
    # ============================================================

    "target_R": [
        0.5,
        0.75,
        1.0,
    ],

    # ============================================================
    # INTRADAY EMA
    # ============================================================

    # Disable EMA confirmation for diagnostic testing.
    "intraday_ema_lengths": [
        None,
    ],

    # ============================================================
    # ORB RANGE FILTER
    # ============================================================

    # Relax substantially for diagnostic purposes.
    "min_orb_range_pct": 0.02,
    "max_orb_range_pct": 3.00,

    # ============================================================
    # EXECUTION MODEL
    # ============================================================

    "slippage_pct": 0.02,
    "transaction_cost_pct": 0.05,

    # ============================================================
    # WALK FORWARD
    # ============================================================

    # Not enough data for meaningful WFA in this diagnostic run.
    "train_days": 20,
    "validation_days": 10,

    # ============================================================
    # DATA
    # ============================================================

    "intraday_intervals": [
        "1m",
        "2m",
        "5m",
        "15m",
    ],

    "download_retries": 3,
    "retry_delay": 2,

    # ============================================================
    # CACHE
    # ============================================================

    "cache_dir": "./strategy_A_cache",
    "output_dir": "./strategy_A_results",

    # ============================================================
    # OPTIMIZATION
    # ============================================================

    "max_parameter_combinations": 20,
}

# ================================================================
# 3. DIRECTORIES
# ================================================================

CACHE_DIR = Path(
    CONFIG["cache_dir"]
)

OUTPUT_DIR = Path(
    CONFIG["output_dir"]
)

CACHE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 4. NSE UNIVERSE
# ================================================================

NSE_STOCKS = [

    "ADANIENT",
    "ADANIPORTS",
    "APOLLOHOSP",
    "ASIANPAINT",
    "AXISBANK",
    "BAJAJ-AUTO",
    "BAJFINANCE",
    "BAJAJFINSV",
    "BEL",
    "BHARTIARTL",
    "BPCL",
    "BRITANNIA",
    "CIPLA",
    "COALINDIA",
    "DIVISLAB",
    "DRREDDY",
    "EICHERMOT",
    "ETERNAL",
    "GRASIM",
    "HCLTECH",
    "HDFCBANK",
    "HDFCLIFE",
    "HEROMOTOCO",
    "HINDALCO",
    "HINDUNILVR",
    "HINDPETRO",
    "ICICIBANK",
    "INDUSINDBK",
    "INFY",
    "ITC",
    "JINDALSTEL",
    "JSWSTEEL",
    "KOTAKBANK",
    "LT",
    "M&M",
    "MARUTI",
    "MAXHEALTH",
    "NESTLEIND",
    "NTPC",
    "ONGC",
    "POWERGRID",
    "RELIANCE",
    "SBILIFE",
    "SBIN",
    "SHRIRAMFIN",
    "SUNPHARMA",
    "TATACONSUM",
    "TATASTEEL",
    "TCS",
    "TECHM",
    "TITAN",
    "TRENT",
    "ULTRACEMCO",
    "WIPRO",

]


YAHOO_SYMBOLS = {
    symbol: symbol + ".NS"
    for symbol in NSE_STOCKS
}


NIFTY_SYMBOL = "^NSEI"


# ================================================================
# 5. DATA STATUS LOG
# ================================================================

DATA_STATUS = []


def log_data_status(
    symbol,
    date,
    requested_interval,
    used_interval,
    status,
    rows=0,
    error=""
):

    DATA_STATUS.append({

        "symbol": symbol,

        "date": str(date),

        "requested_interval":
            requested_interval,

        "used_interval":
            used_interval,

        "status":
            status,

        "rows":
            rows,

        "error":
            str(error),

    })


# ================================================================
# 6. TRADE OBJECT
# ================================================================

@dataclass
class Trade:

    date: object

    symbol: str

    direction: str

    data_interval: str

    entry_time: object

    exit_time: object

    entry_price: float

    exit_price: float

    stop_price: float

    target_price: float

    quantity: int

    risk_rupees: float

    pnl_gross: float

    costs: float

    pnl_net: float

    R_multiple: float

    exit_reason: str

    trend_score: float

    trend_direction: str

    daily_ema: int

    orb_minutes: int

    volume_multiplier: float

    target_R: float

    trade_window: str

    intraday_ema: object


# ================================================================
# 7. BASIC DATA CLEANING
# ================================================================

def clean_ohlcv(
    df
):

    if df is None:
        return None

    if df.empty:
        return None

    df = df.copy()

    # Flatten yfinance MultiIndex.
    if isinstance(
        df.columns,
        pd.MultiIndex
    ):

        df.columns = [
            c[0]
            if isinstance(c, tuple)
            else c
            for c in df.columns
        ]

    required = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        c for c in required
        if c not in df.columns
    ]

    if missing:
        return None

    df = df[required].copy()

    # Convert numeric.
    for column in required:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
        ]
    )

    # Remove duplicate timestamps.
    df = df[
        ~df.index.duplicated(
            keep="last"
        )
    ]

    # Sort.
    df = df.sort_index()

    # Convert timezone to India.
    try:

        if getattr(
            df.index,
            "tz",
            None
        ) is not None:

            df.index = (
                df.index
                .tz_convert(
                    "Asia/Kolkata"
                )
                .tz_localize(None)
            )

    except Exception:
        pass

    # Restrict intraday data to NSE regular hours.
    if isinstance(
        df.index,
        pd.DatetimeIndex
    ):

        times = df.index.time

        if (
            len(times) > 0
            and any(
                t != datetime.min.time()
                for t in times[:min(len(times), 10)]
            )
        ):

            df = df.between_time(
                "09:15",
                "15:30"
            )

    if df.empty:
        return None

    return df


# ================================================================
# 8. SAFE YAHOO DOWNLOAD
# ================================================================

def safe_yahoo_download(
    ticker,
    start,
    end,
    interval
):

    last_error = ""

    for attempt in range(
        CONFIG["download_retries"]
    ):

        try:

            df = yf.download(

                ticker,

                start=start,

                end=end,

                interval=interval,

                auto_adjust=False,

                progress=False,

                threads=False,

                prepost=False,

            )

            df = clean_ohlcv(
                df
            )

            if (
                df is not None
                and not df.empty
            ):

                return df, ""

            last_error = (
                "Empty dataframe"
            )

        except Exception as e:

            last_error = str(e)

            time.sleep(
                CONFIG["retry_delay"]
            )

    return None, last_error


# ================================================================
# 9. CACHE PATH
# ================================================================

def cache_path(
    symbol,
    date,
    interval
):

    safe_symbol = (
        symbol
        .replace("/", "_")
        .replace("&", "_")
    )

    return (
        CACHE_DIR
        / f"{safe_symbol}_{date}_{interval}.pkl"
    )


# ================================================================
# 10. GET INTRADAY DATA WITH FALLBACK
# ================================================================

def get_intraday_data(
    symbol,
    date
):

    """
    Try:

        1m
        2m
        5m
        15m

    in that order.

    The first usable dataset wins.

    If no interval is available:
        return None
    """

    date = pd.Timestamp(
        date
    ).date()

    # ------------------------------------------------------------
    # Try each interval
    # ------------------------------------------------------------

    for interval in CONFIG[
        "intraday_intervals"
    ]:

        path = cache_path(
            symbol,
            date,
            interval
        )

        # --------------------------------------------------------
        # CACHE
        # --------------------------------------------------------

        if path.exists():

            try:

                df = pd.read_pickle(
                    path
                )

                if (
                    df is not None
                    and not df.empty
                ):

                    log_data_status(

                        symbol,

                        date,

                        interval,

                        interval,

                        "CACHE",

                        len(df),

                    )

                    return df, interval

            except Exception:
                pass

        # --------------------------------------------------------
        # DOWNLOAD
        # --------------------------------------------------------

        start = (
            pd.Timestamp(date)
        )

        end = (
            start
            + pd.Timedelta(days=1)
        )

        df, error = safe_yahoo_download(

            YAHOO_SYMBOLS[
                symbol
            ],

            start.strftime(
                "%Y-%m-%d"
            ),

            end.strftime(
                "%Y-%m-%d"
            ),

            interval,

        )

        # --------------------------------------------------------
        # VALID DATA
        # --------------------------------------------------------

        if (
            df is not None
            and not df.empty
        ):

            try:

                df.to_pickle(
                    path
                )

            except Exception:
                pass

            log_data_status(

                symbol,

                date,

                interval,

                interval,

                "DOWNLOADED",

                len(df),

            )

            return df, interval

        # --------------------------------------------------------
        # FALLBACK
        # --------------------------------------------------------

        log_data_status(

            symbol,

            date,

            interval,

            "",

            "UNAVAILABLE",

            0,

            error,

        )

    # ------------------------------------------------------------
    # Nothing available
    # ------------------------------------------------------------

    log_data_status(

        symbol,

        date,

        "ALL",

        "",

        "NO_DATA",

        0,

        "No usable intraday interval",

    )

    return None, None


# ================================================================
# 11. DAILY DATA
# ================================================================

def download_daily_data():

    daily_data = {}

    print(
        "\nDownloading daily data..."
    )

    for symbol in tqdm(
        NSE_STOCKS,
        desc="Daily"
    ):

        ticker = YAHOO_SYMBOLS[
            symbol
        ]

        try:

            df = yf.download(

                ticker,

                start=CONFIG[
                    "start_date"
                ],

                end=CONFIG[
                    "end_date"
                ],

                interval="1d",

                auto_adjust=False,

                progress=False,

                threads=False,

            )

            df = clean_ohlcv(
                df
            )

            if (
                df is not None
                and not df.empty
            ):

                daily_data[
                    symbol
                ] = df

        except Exception as e:

            print(
                f"[DAILY ERROR] "
                f"{symbol}: {e}"
            )

    print(
        f"\nDaily datasets loaded: "
        f"{len(daily_data)}"
    )

    return daily_data


# ================================================================
# 12. NIFTY DAILY
# ================================================================

def download_nifty_daily():

    try:

        df = yf.download(

            NIFTY_SYMBOL,

            start=CONFIG[
                "start_date"
            ],

            end=CONFIG[
                "end_date"
            ],

            interval="1d",

            auto_adjust=False,

            progress=False,

            threads=False,

        )

        return clean_ohlcv(
            df
        )

    except Exception as e:

        print(
            f"NIFTY daily error: {e}"
        )

        return None


# ================================================================
# 13. EMA
# ================================================================

def ema(
    series,
    length
):

    return (
        series
        .ewm(
            span=length,
            adjust=False,
            min_periods=length
        )
        .mean()
    )


# ================================================================
# 14. DAILY TREND
# ================================================================

def calculate_daily_trend(
    df,
    ema_length
):

    data = df.copy()

    data["EMA"] = ema(
        data["Close"],
        ema_length
    )

    data["EMA_SLOPE"] = (
        data["EMA"].diff()
    )

    data["HIGH_3"] = (
        data["High"]
        .rolling(3)
        .max()
        .shift(1)
    )

    data["LOW_3"] = (
        data["Low"]
        .rolling(3)
        .min()
        .shift(1)
    )

    data["PREV_CLOSE"] = (
        data["Close"].shift(1)
    )

    bullish_score = np.zeros(
        len(data)
    )

    bearish_score = np.zeros(
        len(data)
    )

    # Close vs EMA
    bullish_score += (
        data["Close"]
        > data["EMA"]
    ).astype(int)

    bearish_score += (
        data["Close"]
        < data["EMA"]
    ).astype(int)

    # EMA slope
    bullish_score += (
        data["EMA_SLOPE"]
        > 0
    ).astype(int)

    bearish_score += (
        data["EMA_SLOPE"]
        < 0
    ).astype(int)

    # Higher highs
    bullish_score += (
        data["High"]
        > data["HIGH_3"]
    ).astype(int)

    # Lower lows
    bearish_score += (
        data["Low"]
        < data["LOW_3"]
    ).astype(int)

    # Previous close
    bullish_score += (
        data["Close"]
        > data["PREV_CLOSE"]
    ).astype(int)

    bearish_score += (
        data["Close"]
        < data["PREV_CLOSE"]
    ).astype(int)

    data["BULLISH_SCORE"] = (
        bullish_score
    )

    data["BEARISH_SCORE"] = (
        bearish_score
    )

    data["TREND_SCORE"] = np.maximum(
        bullish_score,
        bearish_score
    )

    data["TREND"] = np.where(

        bullish_score > bearish_score,

        "BULLISH",

        np.where(

            bearish_score > bullish_score,

            "BEARISH",

            "NEUTRAL"

        )

    )

    data["EMA_DISTANCE_PCT"] = (
        (
            data["Close"]
            - data["EMA"]
        )
        / data["EMA"]
        * 100
    )

    return data


# ================================================================
# 15. DAILY RANKING
# ================================================================

def rank_stocks_for_date(
    daily_data,
    date,
    ema_length
):

    bullish = []

    bearish = []

    date = pd.Timestamp(
        date
    )

    for symbol, df in daily_data.items():

        # Critical:
        #
        # Only data strictly before today's session.
        #
        # This prevents look-ahead bias.

        history = df[
            df.index < date
        ]

        if len(history) < (
            ema_length + 5
        ):

            continue

        try:

            trend = (
                calculate_daily_trend(
                    history,
                    ema_length
                )
            )

            row = trend.iloc[-1]

        except Exception:
            continue

        if pd.isna(
            row["TREND_SCORE"]
        ):
            continue

        score = (

            row["TREND_SCORE"]

            + abs(
                row[
                    "EMA_DISTANCE_PCT"
                ]
            )

        )

        record = {

            "symbol":
                symbol,

            "trend":
                row["TREND"],

            "trend_score":
                row["TREND_SCORE"],

            "ema_distance_pct":
                row["EMA_DISTANCE_PCT"],

            "ranking_score":
                score,

        }

        if (
            row["TREND"]
            == "BULLISH"
            and
            row["TREND_SCORE"]
            >= CONFIG[
                "minimum_trend_score"
            ]
        ):

            bullish.append(
                record
            )

        elif (
            row["TREND"]
            == "BEARISH"
            and
            row["TREND_SCORE"]
            >= CONFIG[
                "minimum_trend_score"
            ]
        ):

            bearish.append(
                record
            )

    bullish = pd.DataFrame(
        bullish
    )

    bearish = pd.DataFrame(
        bearish
    )

    if not bullish.empty:

        bullish = (
            bullish
            .sort_values(
                "ranking_score",
                ascending=False
            )
            .head(
                CONFIG[
                    "top_n_long"
                ]
            )
        )

    if not bearish.empty:

        bearish = (
            bearish
            .sort_values(
                "ranking_score",
                ascending=False
            )
            .head(
                CONFIG[
                    "top_n_short"
                ]
            )
        )

    return bullish, bearish


# ================================================================
# 16. NIFTY INTRADAY
# ================================================================

def get_nifty_intraday(
    date
):

    """
    Same adaptive data philosophy:

        1m -> 2m -> 5m -> 15m
    """

    # We don't put NIFTY in the normal stock cache
    # because it has its own symbol.

    for interval in CONFIG[
        "intraday_intervals"
    ]:

        filename = (
            CACHE_DIR
            / f"NIFTY_{date}_{interval}.pkl"
        )

        if filename.exists():

            try:

                df = pd.read_pickle(
                    filename
                )

                if (
                    df is not None
                    and not df.empty
                ):

                    return df, interval

            except Exception:
                pass

        start = pd.Timestamp(
            date
        )

        end = (
            start
            + pd.Timedelta(days=1)
        )

        df, error = safe_yahoo_download(

            NIFTY_SYMBOL,

            start.strftime(
                "%Y-%m-%d"
            ),

            end.strftime(
                "%Y-%m-%d"
            ),

            interval,

        )

        if (
            df is not None
            and not df.empty
        ):

            try:
                df.to_pickle(
                    filename
                )
            except Exception:
                pass

            return df, interval

    return None, None


# ================================================================
# 17. NIFTY REGIME
# ================================================================

def nifty_regime(
    nifty_df,
    timestamp
):

    if (
        nifty_df is None
        or nifty_df.empty
    ):

        return "UNKNOWN"

    data = nifty_df[
        nifty_df.index <= timestamp
    ].copy()

    if len(data) < 13:
        return "UNKNOWN"

    data["EMA8"] = ema(
        data["Close"],
        8
    )

    row = data.iloc[-1]

    if pd.isna(
        row["EMA8"]
    ):

        return "UNKNOWN"

    recent = data.tail(10)

    higher_highs = (
        recent["High"].iloc[-1]
        >
        recent["High"].iloc[0]
    )

    lower_lows = (
        recent["Low"].iloc[-1]
        <
        recent["Low"].iloc[0]
    )

    if (
        row["Close"]
        > row["EMA8"]
        and higher_highs
    ):

        return "BULLISH"

    if (
        row["Close"]
        < row["EMA8"]
        and lower_lows
    ):

        return "BEARISH"

    return "NEUTRAL"


# ================================================================
# 18. ORB
# ================================================================

def calculate_orb(
    df,
    orb_minutes
):

    if (
        df is None
        or df.empty
    ):

        return None

    date = (
        df.index[0]
        .date()
    )

    market_open = pd.Timestamp(
        f"{date} 09:15"
    )

    orb_end = (
        market_open
        + pd.Timedelta(
            minutes=orb_minutes
        )
    )

    orb = df[
        (
            df.index
            >= market_open
        )
        &
        (
            df.index
            < orb_end
        )
    ]

    if orb.empty:
        return None

    opening_price = (
        orb["Open"].iloc[0]
    )

    high = orb["High"].max()

    low = orb["Low"].min()

    return {

        "high":
            high,

        "low":
            low,

        "open":
            opening_price,

        "range":
            high - low,

        "range_pct":
            (
                (high - low)
                / opening_price
                * 100
            ),

        "end":
            orb_end,

    }


# ================================================================
# 19. VOLUME BASELINE
# ================================================================

def volume_baseline(
    df,
    timestamp,
    lookback=20
):

    historical = df[
        df.index < timestamp
    ]

    if len(historical) < lookback:
        return np.nan

    return (
        historical["Volume"]
        .tail(lookback)
        .mean()
    )


# ================================================================
# 20. COST MODEL
# ================================================================

def transaction_cost(
    entry,
    exit,
    quantity
):

    turnover = (
        abs(entry * quantity)
        +
        abs(exit * quantity)
    )

    return (
        turnover
        *
        CONFIG[
            "transaction_cost_pct"
        ]
        / 100
    )


# ================================================================
# 21. BACKTEST ONE STOCK/DAY
# ================================================================

def backtest_stock_day(

    symbol,

    df,

    data_interval,

    direction,

    trend_score,

    daily_ema,

    nifty_df,

    orb_minutes,

    volume_multiplier,

    target_R,

    trade_window,

    intraday_ema,

):

    if (
        df is None
        or df.empty
    ):

        return None

    orb = calculate_orb(
        df,
        orb_minutes
    )

    if orb is None:
        return None

    # ------------------------------------------------------------
    # RANGE FILTER
    # ------------------------------------------------------------

    if (
        orb["range_pct"]
        <
        CONFIG[
            "min_orb_range_pct"
        ]
    ):

        return None

    if (
        orb["range_pct"]
        >
        CONFIG[
            "max_orb_range_pct"
        ]
    ):

        return None

    date = (
        df.index[0]
        .date()
    )

    window_start = pd.Timestamp(
        f"{date} "
        f"{trade_window[0]}"
    )

    window_end = pd.Timestamp(
        f"{date} "
        f"{trade_window[1]}"
    )

    data = df[
        (
            df.index
            >= orb["end"]
        )
        &
        (
            df.index
            <= window_end
        )
    ].copy()

    if data.empty:
        return None

    # ------------------------------------------------------------
    # INTRADAY EMA
    # ------------------------------------------------------------

    if intraday_ema is not None:

        data["EMA_CONFIRM"] = ema(
            data["Close"],
            intraday_ema
        )

    # ------------------------------------------------------------
    # FIND ENTRY
    # ------------------------------------------------------------

    entry = None

    for timestamp, row in data.iterrows():

        if timestamp < window_start:
            continue

        regime = nifty_regime(
            nifty_df,
            timestamp
        )

        close = row["Close"]

        # ========================================================
        # LONG
        # ========================================================

        if direction == "LONG":

            if regime != "BULLISH":
                continue

            if close <= orb["high"]:
                continue

            baseline = (
                volume_baseline(
                    df,
                    timestamp
                )
            )

            if pd.isna(baseline):
                continue

            if (
                row["Volume"]
                <
                baseline
                * volume_multiplier
            ):

                continue

            if intraday_ema is not None:

                if pd.isna(
                    row["EMA_CONFIRM"]
                ):

                    continue

                if (
                    close
                    <=
                    row["EMA_CONFIRM"]
                ):

                    continue

            entry = {

                "timestamp":
                    timestamp,

                "price":
                    close,

            }

            break

        # ========================================================
        # SHORT
        # ========================================================

        elif direction == "SHORT":

            if regime != "BEARISH":
                continue

            if close >= orb["low"]:
                continue

            baseline = (
                volume_baseline(
                    df,
                    timestamp
                )
            )

            if pd.isna(baseline):
                continue

            if (
                row["Volume"]
                <
                baseline
                * volume_multiplier
            ):

                continue

            if intraday_ema is not None:

                if pd.isna(
                    row["EMA_CONFIRM"]
                ):

                    continue

                if (
                    close
                    >=
                    row["EMA_CONFIRM"]
                ):

                    continue

            entry = {

                "timestamp":
                    timestamp,

                "price":
                    close,

            }

            break

    if entry is None:
        return None

    # ============================================================
    # STOP
    # ============================================================

    if direction == "LONG":

        stop = orb["low"]

        risk_per_share = (
            entry["price"]
            - stop
        )

    else:

        stop = orb["high"]

        risk_per_share = (
            stop
            - entry["price"]
        )

    if risk_per_share <= 0:
        return None

    # ============================================================
    # TARGET
    # ============================================================

    if direction == "LONG":

        target = (
            entry["price"]
            +
            risk_per_share
            * target_R
        )

    else:

        target = (
            entry["price"]
            -
            risk_per_share
            * target_R
        )

    # ============================================================
    # POSITION SIZE
    # ============================================================

    max_loss = (
        CONFIG[
            "initial_capital"
        ]
        *
        CONFIG[
            "risk_per_trade"
        ]
    )

    quantity = int(
        max_loss
        /
        risk_per_share
    )

    if quantity <= 0:
        return None

    # ============================================================
    # AFTER ENTRY
    # ============================================================

    post_entry = data[
        data.index
        >
        entry["timestamp"]
    ]

    exit_price = None

    exit_time = None

    exit_reason = None

    for timestamp, row in post_entry.iterrows():

        high = row["High"]

        low = row["Low"]

        if direction == "LONG":

            # Conservative:
            # stop wins if both touched.
            if (
                low <= stop
                and
                high >= target
            ):

                exit_price = stop

                exit_time = timestamp

                exit_reason = (
                    "STOP_SAME_CANDLE"
                )

                break

            if low <= stop:

                exit_price = stop

                exit_time = timestamp

                exit_reason = "STOP"

                break

            if high >= target:

                exit_price = target

                exit_time = timestamp

                exit_reason = "TARGET"

                break

        else:

            if (
                high >= stop
                and
                low <= target
            ):

                exit_price = stop

                exit_time = timestamp

                exit_reason = (
                    "STOP_SAME_CANDLE"
                )

                break

            if high >= stop:

                exit_price = stop

                exit_time = timestamp

                exit_reason = "STOP"

                break

            if low <= target:

                exit_price = target

                exit_time = timestamp

                exit_reason = "TARGET"

                break

    # ============================================================
    # TIME EXIT
    # ============================================================

    if exit_price is None:

        eligible = df[
            df.index
            <= window_end
        ]

        if eligible.empty:
            return None

        last = eligible.iloc[-1]

        exit_price = (
            last["Close"]
        )

        exit_time = last.name

        exit_reason = (
            "TIME_EXIT"
        )

    # ============================================================
    # SLIPPAGE
    # ============================================================

    slip = (
        CONFIG[
            "slippage_pct"
        ]
        / 100
    )

    if direction == "LONG":

        actual_entry = (
            entry["price"]
            *
            (1 + slip)
        )

        actual_exit = (
            exit_price
            *
            (1 - slip)
        )

        pnl_gross = (
            actual_exit
            -
            actual_entry
        ) * quantity

    else:

        actual_entry = (
            entry["price"]
            *
            (1 - slip)
        )

        actual_exit = (
            exit_price
            *
            (1 + slip)
        )

        pnl_gross = (
            actual_entry
            -
            actual_exit
        ) * quantity

    # ============================================================
    # COST
    # ============================================================

    costs = transaction_cost(

        actual_entry,

        actual_exit,

        quantity,

    )

    pnl_net = (
        pnl_gross
        -
        costs
    )

    # ============================================================
    # R
    # ============================================================

    initial_risk = (
        risk_per_share
        *
        quantity
    )

    R = (
        pnl_net
        /
        initial_risk
    )

    return Trade(

        date=date,

        symbol=symbol,

        direction=direction,

        data_interval=data_interval,

        entry_time=entry["timestamp"],

        exit_time=exit_time,

        entry_price=actual_entry,

        exit_price=actual_exit,

        stop_price=stop,

        target_price=target,

        quantity=quantity,

        risk_rupees=initial_risk,

        pnl_gross=pnl_gross,

        costs=costs,

        pnl_net=pnl_net,

        R_multiple=R,

        exit_reason=exit_reason,

        trend_score=trend_score,

        trend_direction=(
            "BULLISH"
            if direction == "LONG"
            else "BEARISH"
        ),

        daily_ema=daily_ema,

        orb_minutes=orb_minutes,

        volume_multiplier=(
            volume_multiplier
        ),

        target_R=target_R,

        trade_window=(
            f"{trade_window[0]}"
            f"-"
            f"{trade_window[1]}"
        ),

        intraday_ema=intraday_ema,

    )


# ================================================================
# 22. METRICS
# ================================================================

def calculate_metrics(
    trades
):

    if not trades:

        return {

            "Trades": 0,

            "Win Rate": 0,

            "Profit Factor": 0,

            "Expectancy": 0,

            "Average Win": 0,

            "Average Loss": 0,

            "Average R": 0,

            "Max Drawdown": 0,

            "Max Consecutive Losses": 0,

            "Winning Days %": 0,

            "Average Trades Per Day": 0,

            "Monthly Return": 0,

            "Total PnL": 0,

        }

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    pnl = df[
        "pnl_net"
    ]

    wins = pnl[
        pnl > 0
    ]

    losses = pnl[
        pnl < 0
    ]

    win_rate = (
        len(wins)
        /
        len(pnl)
        *
        100
    )

    gross_profit = (
        wins.sum()
    )

    gross_loss = abs(
        losses.sum()
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit
            /
            gross_loss
        )

    else:

        profit_factor = np.inf

    expectancy = pnl.mean()

    avg_win = (
        wins.mean()
        if len(wins)
        else 0
    )

    avg_loss = (
        losses.mean()
        if len(losses)
        else 0
    )

    average_R = (
        df["R_multiple"]
        .mean()
    )

    # ------------------------------------------------------------
    # Equity
    # ------------------------------------------------------------

    df = df.sort_values(
        "entry_time"
    )

    equity = (
        CONFIG[
            "initial_capital"
        ]
        +
        df[
            "pnl_net"
        ].cumsum()
    )

    peak = equity.cummax()

    drawdown = (
        equity - peak
    ) / peak * 100

    max_drawdown = abs(
        drawdown.min()
    )

    # ------------------------------------------------------------
    # Consecutive losses
    # ------------------------------------------------------------

    current = 0

    max_losses = 0

    for value in pnl:

        if value < 0:

            current += 1

            max_losses = max(
                max_losses,
                current
            )

        else:

            current = 0

    # ------------------------------------------------------------
    # Winning days
    # ------------------------------------------------------------

    daily = (
        df.groupby(
            "date"
        )["pnl_net"]
        .sum()
    )

    winning_days = (
        daily > 0
    ).sum()

    winning_days_pct = (
        winning_days
        /
        len(daily)
        *
        100
        if len(daily)
        else 0
    )

    # ------------------------------------------------------------
    # Average trades/day
    # ------------------------------------------------------------

    average_trades_day = (
        len(df)
        /
        df["date"].nunique()
    )

    # ------------------------------------------------------------
    # Monthly return
    # ------------------------------------------------------------

    temp = df.copy()

    temp["month"] = (
        pd.to_datetime(
            temp["date"]
        ).dt.to_period("M")
    )

    monthly = (
        temp.groupby(
            "month"
        )["pnl_net"]
        .sum()
    )

    monthly_return = (

        monthly.mean()
        /
        CONFIG[
            "initial_capital"
        ]
        *
        100

        if len(monthly)

        else 0

    )

    return {

        "Trades":
            len(df),

        "Win Rate":
            win_rate,

        "Profit Factor":
            profit_factor,

        "Expectancy":
            expectancy,

        "Average Win":
            avg_win,

        "Average Loss":
            avg_loss,

        "Average R":
            average_R,

        "Max Drawdown":
            max_drawdown,

        "Max Consecutive Losses":
            max_losses,

        "Winning Days %":
            winning_days_pct,

        "Average Trades Per Day":
            average_trades_day,

        "Monthly Return":
            monthly_return,

        "Total PnL":
            pnl.sum(),

    }


# ================================================================
# 23. SHARPE / SORTINO
# ================================================================

def calculate_risk_metrics(
    trades
):

    if not trades:
        return {
            "Sharpe": 0,
            "Sortino": 0,
        }

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    daily = (
        df.groupby(
            "date"
        )["pnl_net"]
        .sum()
    )

    daily_return = (
        daily
        /
        CONFIG[
            "initial_capital"
        ]
    )

    if (
        daily_return.std()
        > 0
    ):

        sharpe = (
            daily_return.mean()
            /
            daily_return.std()
            *
            np.sqrt(252)
        )

    else:

        sharpe = 0

    downside = daily_return[
        daily_return < 0
    ]

    if (
        len(downside)
        and
        downside.std() > 0
    ):

        sortino = (
            daily_return.mean()
            /
            downside.std()
            *
            np.sqrt(252)
        )

    else:

        sortino = 0

    return {

        "Sharpe":
            sharpe,

        "Sortino":
            sortino,

    }


# ================================================================
# 24. COMPOSITE SCORE
# ================================================================

def composite_score(
    metrics
):

    PF = metrics[
        "Profit Factor"
    ]

    if not np.isfinite(PF):
        PF = 10

    pf_component = min(
        PF / 3,
        1
    )

    expectancy_component = min(
        max(
            metrics[
                "Expectancy"
            ] / 1000,
            0
        ),
        1
    )

    win_component = min(
        max(
            metrics[
                "Win Rate"
            ] / 100,
            0
        ),
        1
    )

    dd_component = max(
        0,
        1
        -
        metrics[
            "Max Drawdown"
        ]
        /
        30
    )

    frequency_component = max(
        0,
        1
        -
        metrics[
            "Average Trades Per Day"
        ]
        /
        10
    )

    return (

        0.40
        * pf_component

        +

        0.25
        * expectancy_component

        +

        0.20
        * win_component

        +

        0.10
        * dd_component

        +

        0.05
        * frequency_component

    )


# ================================================================
# 25. PREPARE TRADING DATES
# ================================================================

def get_trading_dates():

    start = pd.Timestamp(
        CONFIG[
            "start_date"
        ]
    )

    end = pd.Timestamp(
        CONFIG[
            "end_date"
        ]
    )

    dates = pd.date_range(
        start,
        end,
        freq="B"
    )

    return [
        d.date()
        for d in dates
    ]


# ================================================================
# 26. PRELOAD / CACHE INTRADAY DATA
# ================================================================

def preload_intraday_data(
    dates,
    daily_data
):

    """
    Downloads data only for stocks that could actually
    become eligible according to the daily ranking.

    This is much more efficient than downloading every
    stock for every day.
    """

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PRELOADING INTRADAY DATA"
    )

    print(
        "=" * 70
    )

    required = set()

    for date in tqdm(
        dates,
        desc="Determining eligible stocks"
    ):

        try:

            bullish, bearish = (
                rank_stocks_for_date(

                    daily_data,

                    pd.Timestamp(date),

                    13,

                )
            )

            if (
                bullish is not None
                and not bullish.empty
            ):

                required.update(
                    bullish[
                        "symbol"
                    ].tolist()
                )

            if (
                bearish is not None
                and not bearish.empty
            ):

                required.update(
                    bearish[
                        "symbol"
                    ].tolist()
                )

        except Exception:
            continue

    print(
        f"\nPotentially required stocks: "
        f"{len(required)}"
    )

    # ------------------------------------------------------------
    # Download
    # ------------------------------------------------------------

    for date in tqdm(
        dates,
        desc="Caching intraday"
    ):

        for symbol in required:

            try:

                get_intraday_data(
                    symbol,
                    date
                )

            except Exception as e:

                log_data_status(

                    symbol,

                    date,

                    "ALL",

                    "",

                    "EXCEPTION",

                    0,

                    e,

                )

    # Save status
    save_data_status()


# ================================================================
# 27. SAVE DATA STATUS
# ================================================================

def save_data_status():

    if not DATA_STATUS:
        return

    df = pd.DataFrame(
        DATA_STATUS
    )

    path = (
        OUTPUT_DIR
        /
        "data_availability.csv"
    )

    df.to_csv(
        path,
        index=False
    )

    print(
        f"\nData availability report:"
        f"\n{path}"
    )


# ================================================================
# 28. RUN ONE PARAMETER SET
# ================================================================

def run_parameter_set(

    daily_data,

    dates,

    daily_ema,

    orb_minutes,

    volume_multiplier,

    target_R,

    trade_window,

    intraday_ema,

    verbose=False,

):

    trades = []

    diagnostics = {
        "stocks_considered": 0,
        "bullish_candidates": 0,
        "bearish_candidates": 0,
        "nifty_bullish_days": 0,
        "nifty_bearish_days": 0,
        "intraday_data_found": 0,
        "intraday_data_missing": 0,
        "orb_created": 0,
        "orb_range_rejected": 0,
        "volume_rejected": 0,
        "breakout_candidates": 0,
        "ema_rejected": 0,
        "trades_created": 0,
    }

    # Cache NIFTY within this run.
    nifty_cache = {}

    for date in dates:

        try:

            bullish, bearish = (
                rank_stocks_for_date(

                    daily_data,

                    pd.Timestamp(date),

                    daily_ema,

                )
            )

        except Exception:

            continue

        # --------------------------------------------------------
        # NIFTY
        # --------------------------------------------------------

        if date not in nifty_cache:

            try:

                nifty_cache[date] = (
                    get_nifty_intraday(
                        date
                    )
                )

            except Exception:

                nifty_cache[date] = (
                    None,
                    None
                )

        nifty_df, nifty_interval = (
            nifty_cache[date]
        )

        # --------------------------------------------------------
        # LONG
        # --------------------------------------------------------

        if (
            bullish is not None
            and
            not bullish.empty
        ):

            diagnostics["bullish_candidates"] += len(bullish)

            for _, stock in bullish.iterrows():

                symbol = stock[
                    "symbol"
                ]

                diagnostics["stocks_considered"] += 1

                try:

                    intraday, interval = (
                        get_intraday_data(

                            symbol,

                            date,

                        )
                    )

                    if (
                        intraday is None
                        or
                        interval is None
                    ):

                        diagnostics["intraday_data_missing"] += 1
                        continue

                    diagnostics["intraday_data_found"] += 1

                    trade = (
                        backtest_stock_day(

                            symbol=symbol,

                            df=intraday,

                            data_interval=interval,

                            direction="LONG",

                            trend_score=
                                stock[
                                    "trend_score"
                                ],

                            daily_ema=daily_ema,

                            nifty_df=nifty_df,

                            orb_minutes=
                                orb_minutes,

                            volume_multiplier=
                                volume_multiplier,

                            target_R=target_R,

                            trade_window=
                                trade_window,

                            intraday_ema=
                                intraday_ema,

                        )
                    )

                    if trade is not None:

                        trades.append(trade)
                        diagnostics["trades_created"] += 1

                except Exception as e:

                    if verbose:

                        print(
                            f"LONG ERROR "
                            f"{symbol} "
                            f"{date}: "
                            f"{e}"
                        )

        # --------------------------------------------------------
        # SHORT
        # --------------------------------------------------------

        if (
            bearish is not None
            and
            not bearish.empty
        ):

            diagnostics["bearish_candidates"] += len(bearish)

            for _, stock in bearish.iterrows():

                symbol = stock[
                    "symbol"
                ]

                diagnostics["stocks_considered"] += 1

                try:

                    intraday, interval = (
                        get_intraday_data(

                            symbol,

                            date,

                        )
                    )

                    if (
                        intraday is None
                        or
                        interval is None
                    ):

                        diagnostics["intraday_data_missing"] += 1
                        continue

                    diagnostics["intraday_data_found"] += 1

                    trade = (
                        backtest_stock_day(

                            symbol=symbol,

                            df=intraday,

                            data_interval=interval,

                            direction="SHORT",

                            trend_score=
                                stock[
                                    "trend_score"
                                ],

                            daily_ema=daily_ema,

                            nifty_df=nifty_df,

                            orb_minutes=
                                orb_minutes,

                            volume_multiplier=
                                volume_multiplier,

                            target_R=target_R,

                            trade_window=
                                trade_window,

                            intraday_ema=
                                intraday_ema,

                        )
                    )

                    if trade is not None:

                        trades.append(trade)
                        diagnostics["trades_created"] += 1

                except Exception as e:

                    if verbose:

                        print(
                            f"SHORT ERROR "
                            f"{symbol} "
                            f"{date}: "
                            f"{e}"
                        )

    print("\n" + "=" * 70)
    print("STRATEGY A DIAGNOSTICS")
    print("=" * 70)

    for key, value in diagnostics.items():
        print(f"{key:<30}: {value}")

    print("=" * 70)

    return trades


# ================================================================
# 29. PARAMETER GRID
# ================================================================

def create_parameter_grid():

    combinations = list(

        itertools.product(

            CONFIG[
                "daily_ema_lengths"
            ],

            CONFIG[
                "orb_minutes"
            ],

            CONFIG[
                "volume_multipliers"
            ],

            CONFIG[
                "target_R"
            ],

            CONFIG[
                "trade_windows"
            ],

            CONFIG[
                "intraday_ema_lengths"
            ],

        )

    )

    columns = [

        "daily_ema",

        "orb_minutes",

        "volume_multiplier",

        "target_R",

        "trade_window",

        "intraday_ema",

    ]

    grid = pd.DataFrame(
        combinations,
        columns=columns
    )

    return grid


# ================================================================
# 30. OPTIMIZATION
# ================================================================

def optimize_parameters(

    daily_data,

    dates,

    max_combinations=None,

):

    grid = create_parameter_grid()

    if (
        max_combinations
        is not None
    ):

        grid = grid.head(
            max_combinations
        )

    results = []

    print(
        f"\nTesting "
        f"{len(grid)} parameter sets..."
    )

    for _, params in tqdm(
        grid.iterrows(),
        total=len(grid),
        desc="Optimization"
    ):

        try:

            trades = (
                run_parameter_set(

                    daily_data=daily_data,

                    dates=dates,

                    daily_ema=int(
                        params[
                            "daily_ema"
                        ]
                    ),

                    orb_minutes=int(
                        params[
                            "orb_minutes"
                        ]
                    ),

                    volume_multiplier=float(
                        params[
                            "volume_multiplier"
                        ]
                    ),

                    target_R=float(
                        params[
                            "target_R"
                        ]
                    ),

                    trade_window=
                        params[
                            "trade_window"
                        ],

                    intraday_ema=(
                        None

                        if pd.isna(
                            params[
                                "intraday_ema"
                            ]
                        )

                        else int(
                            params[
                                "intraday_ema"
                            ]
                        )

                    ),

                )
            )

            metrics = (
                calculate_metrics(
                    trades
                )
            )

            risk = (
                calculate_risk_metrics(
                    trades
                )
            )

            score = (
                composite_score(
                    metrics
                )
            )

            results.append({

                "daily_ema":
                    params[
                        "daily_ema"
                    ],

                "orb_minutes":
                    params[
                        "orb_minutes"
                    ],

                "volume_multiplier":
                    params[
                        "volume_multiplier"
                    ],

                "target_R":
                    params[
                        "target_R"
                    ],

                "trade_window":
                    str(
                        params[
                            "trade_window"
                        ]
                    ),

                "intraday_ema":
                    params[
                        "intraday_ema"
                    ],

                **metrics,

                **risk,

                "Composite Score":
                    score,

            })

        except Exception as e:

            print(
                "\nParameter error:",
                e
            )

            traceback.print_exc()

    if not results:

        return pd.DataFrame()

    result = pd.DataFrame(
        results
    )

    result = (
        result
        .sort_values(
            [
                "Composite Score",
                "Profit Factor",
                "Expectancy",
            ],
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    path = (
        OUTPUT_DIR
        /
        "best_parameters.csv"
    )

    result.to_csv(
        path,
        index=False
    )

    return result


# ================================================================
# 31. SAVE TRADES
# ================================================================

def save_trades(
    trades,
    filename
):

    if not trades:
        return

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    path = (
        OUTPUT_DIR
        /
        filename
    )

    df.to_csv(
        path,
        index=False
    )

    return df


# ================================================================
# 32. EQUITY CURVE
# ================================================================

def equity_curve(
    trades
):

    if not trades:
        return None

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    df["entry_time"] = (
        pd.to_datetime(
            df["entry_time"]
        )
    )

    df = df.sort_values(
        "entry_time"
    )

    df["equity"] = (
        CONFIG[
            "initial_capital"
        ]
        +
        df[
            "pnl_net"
        ].cumsum()
    )

    df["peak"] = (
        df["equity"]
        .cummax()
    )

    df["drawdown_pct"] = (

        (
            df["equity"]
            -
            df["peak"]
        )
        /
        df["peak"]
        *
        100

    )

    path = (
        OUTPUT_DIR
        /
        "equity_curve.csv"
    )

    df.to_csv(
        path,
        index=False
    )

    return df


# ================================================================
# 33. STOCK ANALYSIS
# ================================================================

def stock_analysis(
    trades
):

    if not trades:
        return pd.DataFrame()

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    records = []

    for symbol, group in (
        df.groupby(
            "symbol"
        )
    ):

        group_trades = []

        for row in group.to_dict(
            "records"
        ):

            row = {
                k: v
                for k, v
                in row.items()
                if k in Trade.__dataclass_fields__
            }

            group_trades.append(
                Trade(**row)
            )

        metrics = (
            calculate_metrics(
                group_trades
            )
        )

        records.append({

            "Symbol":
                symbol,

            **metrics,

        })

    result = pd.DataFrame(
        records
    )

    result = (
        result
        .sort_values(
            "Profit Factor",
            ascending=False
        )
    )

    result.to_csv(
        OUTPUT_DIR
        /
        "stock_analysis.csv",
        index=False
    )

    return result


# ================================================================
# 34. INTERVAL ANALYSIS
# ================================================================

def interval_analysis(
    trades
):

    if not trades:
        return pd.DataFrame()

    df = pd.DataFrame([
        asdict(t)
        for t in trades
    ])

    records = []

    for interval, group in (
        df.groupby(
            "data_interval"
        )
    ):

        wins = group[
            group["pnl_net"] > 0
        ]

        losses = group[
            group["pnl_net"] < 0
        ]

        gross_profit = (
            wins["pnl_net"].sum()
        )

        gross_loss = abs(
            losses["pnl_net"].sum()
        )

        PF = (
            gross_profit
            /
            gross_loss
            if gross_loss > 0
            else np.inf
        )

        records.append({

            "Data Interval":
                interval,

            "Trades":
                len(group),

            "Win Rate":
                len(wins)
                /
                len(group)
                *
                100,

            "Profit Factor":
                PF,

            "Total PnL":
                group[
                    "pnl_net"
                ].sum(),

            "Average R":
                group[
                    "R_multiple"
                ].mean(),

        })

    result = pd.DataFrame(
        records
    )

    result.to_csv(
        OUTPUT_DIR
        /
        "interval_analysis.csv",
        index=False
    )

    return result


# ================================================================
# 35. DAILY RANKING REPORT
# ================================================================

def generate_daily_rankings(
    daily_data,
    dates,
    ema_length
):

    records = []

    for date in tqdm(
        dates,
        desc="Daily rankings"
    ):

        try:

            bullish, bearish = (
                rank_stocks_for_date(

                    daily_data,

                    pd.Timestamp(date),

                    ema_length,

                )
            )

        except Exception:
            continue

        if (
            bullish is not None
            and
            not bullish.empty
        ):

            for rank, (_, row) in enumerate(

                bullish.iterrows(),

                start=1

            ):

                records.append({

                    "date":
                        date,

                    "side":
                        "LONG",

                    "rank":
                        rank,

                    "symbol":
                        row[
                            "symbol"
                        ],

                    "trend_score":
                        row[
                            "trend_score"
                        ],

                    "ema_distance_pct":
                        row[
                            "ema_distance_pct"
                        ],

                    "ranking_score":
                        row[
                            "ranking_score"
                        ],

                })

        if (
            bearish is not None
            and
            not bearish.empty
        ):

            for rank, (_, row) in enumerate(

                bearish.iterrows(),

                start=1

            ):

                records.append({

                    "date":
                        date,

                    "side":
                        "SHORT",

                    "rank":
                        rank,

                    "symbol":
                        row[
                            "symbol"
                        ],

                    "trend_score":
                        row[
                            "trend_score"
                        ],

                    "ema_distance_pct":
                        row[
                            "ema_distance_pct"
                        ],

                    "ranking_score":
                        row[
                            "ranking_score"
                        ],

                })

    result = pd.DataFrame(
        records
    )

    result.to_csv(
        OUTPUT_DIR
        /
        "daily_stock_ranking.csv",
        index=False
    )

    return result


# ================================================================
# 36. WALK-FORWARD WINDOWS
# ================================================================

def create_walk_forward_windows(
    dates
):

    dates = sorted(
        dates
    )

    windows = []

    start = 0

    while True:

        train_end = (
            start
            +
            CONFIG[
                "train_days"
            ]
        )

        validation_end = (
            train_end
            +
            CONFIG[
                "validation_days"
            ]
        )

        if (
            validation_end
            >
            len(dates)
        ):

            break

        windows.append({

            "train_start":
                dates[start],

            "train_end":
                dates[
                    train_end - 1
                ],

            "validation_start":
                dates[
                    train_end
                ],

            "validation_end":
                dates[
                    validation_end - 1
                ],

        })

        start += (
            CONFIG[
                "validation_days"
            ]
        )

    return windows


# ================================================================
# 37. WALK-FORWARD
# ================================================================

def walk_forward_analysis(
    daily_data,
    dates
):

    windows = (
        create_walk_forward_windows(
            dates
        )
    )

    results = []

    for window_number, window in enumerate(
        windows,
        start=1
    ):

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"WALK-FORWARD WINDOW "
            f"{window_number}"
        )

        print(
            "=" * 70
        )

        train_dates = [

            d for d in dates

            if (
                window[
                    "train_start"
                ]
                <= d
                <= window[
                    "train_end"
                ]
            )

        ]

        validation_dates = [

            d for d in dates

            if (
                window[
                    "validation_start"
                ]
                <= d
                <= window[
                    "validation_end"
                ]
            )

        ]

        # --------------------------------------------------------
        # Optimize TRAIN
        # --------------------------------------------------------

        train_results = (
            optimize_parameters(

                daily_data,

                train_dates,

                max_combinations=(
                    CONFIG[
                        "max_parameter_combinations"
                    ]
                ),

            )
        )

        if train_results.empty:
            continue

        best = (
            train_results.iloc[0]
        )

        # --------------------------------------------------------
        # Recover trade window
        # --------------------------------------------------------

        try:

            trade_window = eval(
                best[
                    "trade_window"
                ]
            )

        except Exception:

            trade_window = (
                "09:20",
                "10:30"
            )

        # --------------------------------------------------------
        # Validation
        # --------------------------------------------------------

        validation_trades = (
            run_parameter_set(

                daily_data=

                    daily_data,

                dates=

                    validation_dates,

                daily_ema=

                    int(
                        best[
                            "daily_ema"
                        ]
                    ),

                orb_minutes=

                    int(
                        best[
                            "orb_minutes"
                        ]
                    ),

                volume_multiplier=

                    float(
                        best[
                            "volume_multiplier"
                        ]
                    ),

                target_R=

                    float(
                        best[
                            "target_R"
                        ]
                    ),

                trade_window=

                    trade_window,

                intraday_ema=(

                    None

                    if pd.isna(
                        best[
                            "intraday_ema"
                        ]
                    )

                    else int(
                        best[
                            "intraday_ema"
                        ]
                    )

                ),

            )
        )

        metrics = (
            calculate_metrics(
                validation_trades
            )
        )

        risk = (
            calculate_risk_metrics(
                validation_trades
            )
        )

        results.append({

            "window":
                window_number,

            "train_start":
                window[
                    "train_start"
                ],

            "train_end":
                window[
                    "train_end"
                ],

            "validation_start":
                window[
                    "validation_start"
                ],

            "validation_end":
                window[
                    "validation_end"
                ],

            "daily_ema":
                best[
                    "daily_ema"
                ],

            "orb_minutes":
                best[
                    "orb_minutes"
                ],

            "volume_multiplier":
                best[
                    "volume_multiplier"
                ],

            "target_R":
                best[
                    "target_R"
                ],

            "trade_window":
                best[
                    "trade_window"
                ],

            "intraday_ema":
                best[
                    "intraday_ema"
                ],

            **metrics,

            **risk,

        })

    result = pd.DataFrame(
        results
    )

    result.to_csv(
        OUTPUT_DIR
        /
        "walk_forward_results.csv",
        index=False
    )

    return result


# ================================================================
# 38. FINAL REPORT
# ================================================================

def generate_final_report(
    optimization,
    walk_forward
):

    rows = []

    # ------------------------------------------------------------
    # Best IS
    # ------------------------------------------------------------

    if (
        optimization is not None
        and
        not optimization.empty
    ):

        best = (
            optimization.iloc[0]
        )

        rows.append({

            "Type":
                "Best In-Sample",

            "Daily EMA":
                best[
                    "daily_ema"
                ],

            "ORB Minutes":
                best[
                    "orb_minutes"
                ],

            "Volume Multiplier":
                best[
                    "volume_multiplier"
                ],

            "Target R":
                best[
                    "target_R"
                ],

            "Trade Window":
                best[
                    "trade_window"
                ],

            "Intraday EMA":
                best[
                    "intraday_ema"
                ],

            "Trades":
                best[
                    "Trades"
                ],

            "Win Rate":
                best[
                    "Win Rate"
                ],

            "Profit Factor":
                best[
                    "Profit Factor"
                ],

            "Expectancy":
                best[
                    "Expectancy"
                ],

            "Average R":
                best[
                    "Average R"
                ],

            "Sharpe":
                best[
                    "Sharpe"
                ],

            "Sortino":
                best[
                    "Sortino"
                ],

            "Max Drawdown":
                best[
                    "Max Drawdown"
                ],

            "Composite Score":
                best[
                    "Composite Score"
                ],

        })

    # ------------------------------------------------------------
    # Walk-forward
    # ------------------------------------------------------------

    if (
        walk_forward is not None
        and
        not walk_forward.empty
    ):

        rows.append({

            "Type":
                "Walk-Forward Average",

            "Daily EMA":
                walk_forward[
                    "daily_ema"
                ].mode().iloc[0],

            "ORB Minutes":
                walk_forward[
                    "orb_minutes"
                ].mode().iloc[0],

            "Volume Multiplier":
                walk_forward[
                    "volume_multiplier"
                ].mode().iloc[0],

            "Target R":
                walk_forward[
                    "target_R"
                ].mode().iloc[0],

            "Trade Window":
                walk_forward[
                    "trade_window"
                ].mode().iloc[0],

            "Intraday EMA":
                walk_forward[
                    "intraday_ema"
                ].mode().iloc[0],

            "Trades":
                walk_forward[
                    "Trades"
                ].mean(),

            "Win Rate":
                walk_forward[
                    "Win Rate"
                ].mean(),

            "Profit Factor":
                walk_forward[
                    "Profit Factor"
                ].mean(),

            "Expectancy":
                walk_forward[
                    "Expectancy"
                ].mean(),

            "Average R":
                walk_forward[
                    "Average R"
                ].mean(),

            "Sharpe":
                walk_forward[
                    "Sharpe"
                ].mean(),

            "Sortino":
                walk_forward[
                    "Sortino"
                ].mean(),

            "Max Drawdown":
                walk_forward[
                    "Max Drawdown"
                ].mean(),

        })

    result = pd.DataFrame(
        rows
    )

    result.to_csv(
        OUTPUT_DIR
        /
        "final_strategy_report.csv",
        index=False
    )

    return result


# ================================================================
# 39. INITIAL RESEARCH
# ================================================================

def run_initial_research():

    print(
        "\n"
        + "=" * 80
    )

    print(
        "STRATEGY A V2"
    )

    print(
        "=" * 80
    )

    print(
        f"Capital: "
        f"₹{CONFIG['initial_capital']:,.0f}"
    )

    print(
        f"Risk/trade: "
        f"{CONFIG['risk_per_trade']*100:.2f}%"
    )

    print(
        f"Universe: "
        f"{len(NSE_STOCKS)} stocks"
    )

    print(
        "Intraday fallback: "
        "1m -> 2m -> 5m -> 15m"
    )

    print(
        "=" * 80
    )

    # ------------------------------------------------------------
    # DAILY
    # ------------------------------------------------------------

    daily_data = (
        download_daily_data()
    )

    dates = (
        get_trading_dates()
    )

    # ------------------------------------------------------------
    # INITIAL CONFIG
    # ------------------------------------------------------------

    initial_params = {

        "daily_ema":
            13,

        "orb_minutes":
            5,

        "volume_multiplier":
            1.5,

        "target_R":
            1.0,

        "trade_window":
            (
                "09:20",
                "10:30"
            ),

        "intraday_ema":
            None,

    }

    # ------------------------------------------------------------
    # RUN
    # ------------------------------------------------------------

    trades = (
        run_parameter_set(

            daily_data=daily_data,

            dates=dates,

            **initial_params,

            verbose=True,

        )
    )

    # ------------------------------------------------------------
    # METRICS
    # ------------------------------------------------------------

    metrics = (
        calculate_metrics(
            trades
        )
    )

    risk = (
        calculate_risk_metrics(
            trades
        )
    )

    score = (
        composite_score(
            metrics
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "INITIAL RESULTS"
    )

    print(
        "=" * 80
    )

    for key, value in {
        **metrics,
        **risk,
        "Composite Score": score,
    }.items():

        print(
            f"{key:<30}"
            f"{value}"
        )

    # ------------------------------------------------------------
    # SAVE
    # ------------------------------------------------------------

    save_trades(
        trades,
        "all_trades.csv"
    )

    equity = (
        equity_curve(
            trades
        )
    )

    stock = (
        stock_analysis(
            trades
        )
    )

    intervals = (
        interval_analysis(
            trades
        )
    )

    if not stock.empty:

        print(
            "\nTOP STOCKS"
        )

        print(
            stock.head(20).to_string(
                index=False
            )
        )

    if not intervals.empty:

        print(
            "\nRESULTS BY DATA INTERVAL"
        )

        print(
            intervals.to_string(
                index=False
            )
        )

    # ------------------------------------------------------------
    # EQUITY PLOT
    # ------------------------------------------------------------

    if equity is not None:

        plt.figure(
            figsize=(14, 6)
        )

        plt.plot(
            equity[
                "entry_time"
            ],

            equity[
                "equity"
            ]
        )

        plt.title(
            "Strategy A Equity Curve"
        )

        plt.xlabel(
            "Time"
        )

        plt.ylabel(
            "Equity ₹"
        )

        plt.grid(
            alpha=0.3
        )

        plt.show()

    return {

        "daily_data":
            daily_data,

        "trades":
            trades,

        "metrics":
            metrics,

        "risk":
            risk,

        "stock_analysis":
            stock,

        "interval_analysis":
            intervals,

    }


# ================================================================
# 40. FULL PIPELINE
# ================================================================

def run_full_strategy_A():

    print(
        "\n"
        + "#" * 80
    )

    print(
        "# STRATEGY A — FULL RESEARCH"
    )

    print(
        "#" * 80
    )

    # ------------------------------------------------------------
    # Daily data
    # ------------------------------------------------------------

    daily_data = (
        download_daily_data()
    )

    dates = (
        get_trading_dates()
    )

    # ------------------------------------------------------------
    # INITIAL RESEARCH
    # ------------------------------------------------------------

    print(
        "\nSTEP 1: Initial research"
    )

    initial = (
        run_parameter_set(

            daily_data=daily_data,

            dates=dates,

            daily_ema=13,

            orb_minutes=5,

            volume_multiplier=1.5,

            target_R=1.0,

            trade_window=(
                "09:20",
                "10:30"
            ),

            intraday_ema=None,

        )
    )

    initial_metrics = (
        calculate_metrics(
            initial
        )
    )

    print(
        "\nInitial metrics:"
    )

    for k, v in (
        initial_metrics.items()
    ):

        print(
            f"{k:<30}{v}"
        )

    save_trades(
        initial,
        "initial_trades.csv"
    )

    equity_curve(
        initial
    )

    stock_analysis(
        initial
    )

    interval_analysis(
        initial
    )

    # ------------------------------------------------------------
    # DAILY RANKING
    # ------------------------------------------------------------

    print(
        "\nSTEP 2: Daily rankings"
    )

    ranking = (
        generate_daily_rankings(

            daily_data,

            dates,

            13

        )
    )

    # ------------------------------------------------------------
    # OPTIMIZATION
    # ------------------------------------------------------------

    print(
        "\nSTEP 3: Optimization"
    )

    optimization = (
        optimize_parameters(

            daily_data,

            dates,

            CONFIG[
                "max_parameter_combinations"
            ],

        )
    )

    if not optimization.empty:

        print(
            "\nTOP PARAMETERS"
        )

        display(
            optimization.head(20)
        )

    # ------------------------------------------------------------
    # WALK FORWARD
    # ------------------------------------------------------------

    print(
        "\nSTEP 4: Walk-forward"
    )

    walk_forward = (
        walk_forward_analysis(

            daily_data,

            dates,

        )
    )

    if (
        walk_forward is not None
        and
        not walk_forward.empty
    ):

        display(
            walk_forward
        )

    # ------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------

    print(
        "\nSTEP 5: Final report"
    )

    report = (
        generate_final_report(

            optimization,

            walk_forward,

        )
    )

    display(
        report
    )

    # ------------------------------------------------------------
    # SAVE STATUS
    # ------------------------------------------------------------

    save_data_status()

    # ------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "RESEARCH COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"\nResults directory:"
        f"\n{OUTPUT_DIR.resolve()}"
    )

    print(
        "\nGenerated files:"
    )

    for file in sorted(
        OUTPUT_DIR.iterdir()
    ):

        if file.is_file():

            print(
                " ",
                file.name
            )

    return {

        "daily_data":
            daily_data,

        "initial_trades":
            initial,

        "initial_metrics":
            initial_metrics,

        "optimization":
            optimization,

        "walk_forward":
            walk_forward,

        "final_report":
            report,

    }


# ================================================================
# 41. CHOOSE WHAT TO RUN
# ================================================================

# ---------------------------------------------------------------
# FIRST RUN:
#
# Use this.
#
# It performs the initial research only.
# ---------------------------------------------------------------

if __name__ == "__main__":
    # Preserve explicit CONFIG start/end dates for this research run.
    results = run_initial_research()




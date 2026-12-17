# Part 2, Task 2: Create ML-ready features from the cleaned traffic dataset
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FOLDER = Path(__file__).resolve().parent
CLEAN_FILE = FOLDER / "traffic_clean.csv"
FEATURES_FILE = FOLDER / "traffic_features.csv"
LOG_FILE = FOLDER / "pipeline.log"

LOW_VISIBILITY = ["Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]


def add_time_features(df):
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    logger.info("Time features created: hour, day of week, weekend indicator, cyclical encodings")
    return df


def add_weather_features(df):
    weather_dummies = pd.get_dummies(df["weather_main"], prefix="weather", dtype=int)
    df = pd.concat([df, weather_dummies], axis=1)
    df["is_raining"] = ((df["rain_1h"] > 0) | (df["weather_main"] == "Rain")).astype(int)
    df["is_snowing"] = ((df["snow_1h"] > 0) | (df["weather_main"] == "Snow")).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY).astype(int)
    logger.debug(f"Rows flagged: raining={df['is_raining'].sum()}, snowing={df['is_snowing'].sum()}, low visibility={df['is_low_visibility'].sum()}")
    logger.info(f"Weather features created: {weather_dummies.shape[1]} one-hot columns and 3 indicators")
    return df


def add_scaled_features(df):
    for column in ["temp", "clouds_all"]:
        lowest = df[column].min()
        highest = df[column].max()
        logger.debug(f"Scaling {column}: min={lowest}, max={highest}")
        if highest == lowest:
            raise ValueError(f"Cannot scale {column}: all values are the same")
        df[column + "_scaled"] = (df[column] - lowest) / (highest - lowest)
    logger.info("Scaled features created: temp_scaled, clouds_all_scaled")
    return df


def add_congestion_category(df):
    # Target logic: hours are split into four groups at the 25th, 50th and 75th percentiles of traffic_volume.
    # Low <= Q1, Medium <= Q2, High <= Q3, Severe > Q3
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug(f"Traffic volume quartile thresholds: Q1={q1}, Q2={q2}, Q3={q3}")
    df["congestion_category"] = pd.cut(
        df["traffic_volume"],
        bins=[-np.inf, q1, q2, q3, np.inf],
        labels=["Low", "Medium", "High", "Severe"],
    )
    logger.info("Congestion category created from traffic volume quartiles")
    return df


def main():
    debug_mode = "--debug" in sys.argv
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
        force=True,
    )
    logger.setLevel(logging.DEBUG if debug_mode else logging.INFO)

    try:
        df = pd.read_csv(CLEAN_FILE, keep_default_na=False, parse_dates=["date_time"])
        logger.info(f"Shape before feature engineering: {df.shape[0]} rows and {df.shape[1]} columns")
        df = add_time_features(df)
        df = add_weather_features(df)
        df = add_scaled_features(df)
        df = add_congestion_category(df)
        logger.info(f"Shape after feature engineering: {df.shape[0]} rows and {df.shape[1]} columns")
        df.to_csv(FEATURES_FILE, index=False)
        logger.info(f"Features saved to {FEATURES_FILE.name}")
    except FileNotFoundError:
        logger.error(f"File not found: {CLEAN_FILE.name}. Run pipeline.py first", exc_info=True)
        sys.exit(1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.error(f"File could not be read: {CLEAN_FILE.name}", exc_info=True)
        sys.exit(1)
    except Exception:
        logger.error("Feature engineering could not complete", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

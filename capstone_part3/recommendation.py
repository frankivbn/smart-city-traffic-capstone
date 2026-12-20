"""Task 5: Traffic recommendation system. Suggests low-traffic travel windows from historical averages."""
import argparse
import logging
import sys

import pandas as pd

logger = logging.getLogger(__name__)


class DataError(Exception):
    """Raised when the data file cannot be used."""

DATA_FILE = "traffic_features.csv"
LOG_FILE = "recommendation.log"
GOOD_WEATHER = ["Clear", "Clouds"]
MIN_HOURS_OF_DATA = 100
REQUIRED_COLUMNS = ["is_weekend", "weather_main", "hour", "traffic_volume"]


def load_data(path):
    # keep_default_na=False stops pandas reading the text "None" as a missing value
    try:
        df = pd.read_csv(path, usecols=REQUIRED_COLUMNS, keep_default_na=False)
    except FileNotFoundError:
        logger.error("Data file not found: %s", path)
        raise
    except ValueError as exc:
        logger.error("Data file %s is missing required columns %s: %s", path, REQUIRED_COLUMNS, exc)
        raise DataError(str(exc)) from exc
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


def build_table(df):
    df = df.copy()
    df["day_type"] = df["is_weekend"].map({1: "weekend", 0: "weekday"})
    df["weather_group"] = df["weather_main"].isin(GOOD_WEATHER).map({True: "good", False: "poor"})
    table = (df.groupby(["day_type", "weather_group", "hour"])["traffic_volume"]
               .agg(avg_volume="mean", hours_of_data="count").round(0).reset_index())
    logger.info("Built lookup table with %d rows", len(table))
    return table


def best_window(table, day_type, weather_group, length, earliest, latest):
    if not 0 <= earliest < latest <= 24:
        raise ValueError(f"Travel hours must satisfy 0 <= earliest < latest <= 24 (got {earliest} and {latest}).")
    if length < 1 or length > latest - earliest:
        raise ValueError(f"Window length must be between 1 and {latest - earliest} hours (got {length}).")

    rows = table[(table["day_type"] == day_type) & (table["weather_group"] == weather_group)].set_index("hour")
    avg = rows["avg_volume"]
    best_start, best_avg = None, None
    for start in range(earliest, latest - length + 1):
        window_avg = avg.loc[start:start + length - 1].mean()
        if best_avg is None or window_avg < best_avg:
            best_start, best_avg = start, window_avg

    least_data = int(rows.loc[best_start:best_start + length - 1, "hours_of_data"].min())
    if least_data < MIN_HOURS_OF_DATA:
        logger.warning("Recommendation rests on a thin sample: only %d rows for the least-covered hour", least_data)
    day_avg = round(avg.loc[earliest:latest - 1].mean())
    return best_start, best_start + length, round(best_avg), day_avg


def recommend(table, day_type, weather_group, length, earliest, latest):
    start, end, avg, day_avg = best_window(table, day_type, weather_group, length, earliest, latest)
    weather_text = ("good weather (clear or cloudy)" if weather_group == "good"
                    else "poor weather (rain, snow, fog or similar)")
    logger.info("Best window: %02d:00-%02d:00 (average %d vehicles per hour)", start, end, avg)
    return (f"For a {day_type} journey in {weather_text}, consider travelling between "
            f"{start:02d}:00 and {end:02d}:00. Historical traffic then averages about {avg:,} vehicles per hour, "
            f"compared with about {day_avg:,} across {earliest:02d}:00 to {latest:02d}:00.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Recommend a low-traffic travel window for the I-94 corridor.")
    parser.add_argument("day_type", type=str.lower, choices=["weekday", "weekend"], help="type of day")
    parser.add_argument("weather", type=str.lower, choices=["good", "poor"], help="expected weather")
    parser.add_argument("--length", type=int, default=2, help="journey window in hours (default 2)")
    parser.add_argument("--earliest", type=int, default=7, help="earliest hour you can travel (default 7)")
    parser.add_argument("--latest", type=int, default=19, help="hour you must be finished by (default 19)")
    parser.add_argument("--data", default=DATA_FILE, help="features CSV (default %(default)s)")
    parser.add_argument("--debug", action="store_true", help="show DEBUG messages")
    return parser.parse_args(argv)


def setup_logging(debug):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
    )


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.debug)
    logger.info("Command: recommend day_type=%s weather=%s length=%d earliest=%d latest=%d",
                args.day_type, args.weather, args.length, args.earliest, args.latest)
    try:
        table = build_table(load_data(args.data))
        sentence = recommend(table, args.day_type, args.weather, args.length, args.earliest, args.latest)
    except (FileNotFoundError, DataError):
        return 1
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        return 1
    print(sentence)
    return 0


if __name__ == "__main__":
    sys.exit(main())

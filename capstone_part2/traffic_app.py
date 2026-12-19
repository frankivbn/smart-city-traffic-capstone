# Part 2, Task 4: Mini traffic analytics command-line app
#
# Examples:
#   python traffic_app.py query 2017-06-09 16:00
#   python traffic_app.py busiest
#   python traffic_app.py compare
#   python traffic_app.py recommend weekday
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

FOLDER = Path(__file__).resolve().parent
FEATURES_FILE = FOLDER / "traffic_features.csv"
LOG_FILE = FOLDER / "pipeline.log"

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_data():
    df = pd.read_csv(FEATURES_FILE, keep_default_na=False, parse_dates=["date_time"])
    logger.info(f"Data loaded: {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def cmd_query(df, date_text, time_text):
    try:
        when = datetime.strptime(f"{date_text} {time_text}", "%Y-%m-%d %H:%M")
    except ValueError:
        logger.error(f"Invalid date or time: '{date_text} {time_text}'. Expected format: YYYY-MM-DD HH:MM (for example 2017-06-09 16:00)")
        return 1

    rows = df[df["date_time"] == pd.Timestamp(when).floor("h")]
    if rows.empty:
        logger.error(f"No data recorded for {when:%Y-%m-%d %H:00}")
        return 1

    first = rows.iloc[0]
    weather = ", ".join(sorted(rows["weather_description"].unique()))
    temp_c = first["temp"] - 273.15
    print(f"{DAY_NAMES[int(first['day_of_week'])]} {when:%Y-%m-%d %H:00}")
    print(f"  Traffic volume:  {int(first['traffic_volume'])} vehicles")
    print(f"  Congestion:      {first['congestion_category']}")
    print(f"  Weather:         {weather}")
    print(f"  Temperature:     {temp_c:.1f} C")
    return 0


def cmd_busiest(df):
    by_hour = df.groupby("hour")["traffic_volume"].mean().sort_values(ascending=False).head(5)
    print("The 5 busiest hours of the day (average vehicles per hour):")
    for hour, volume in by_hour.items():
        print(f"  {hour:02d}:00  {volume:,.0f}")
    return 0


def cmd_compare(df):
    means = df.groupby("is_weekend")["traffic_volume"].mean()
    weekday, weekend = means[0], means[1]
    print(f"Average weekday traffic: {weekday:,.0f} vehicles per hour")
    print(f"Average weekend traffic: {weekend:,.0f} vehicles per hour")
    print(f"Weekends are {abs(1 - weekend / weekday) * 100:.0f}% {'quieter' if weekend < weekday else 'busier'} than weekdays")
    return 0


def cmd_recommend(df, day_type):
    subset = df[df["is_weekend"] == (1 if day_type == "weekend" else 0)]
    by_hour = subset.groupby("hour")["traffic_volume"].mean()
    daytime = by_hour.loc[6:21].sort_values().head(3).sort_index()
    logger.debug(f"Quietest daytime hours for {day_type}: {daytime.to_dict()}")
    print(f"For a {day_type} journey between 06:00 and 22:00, the quietest times are:")
    for hour, volume in daytime.items():
        print(f"  {hour:02d}:00 to {hour + 1:02d}:00  (about {volume:,.0f} vehicles per hour)")
    print(f"Consider travelling in one of these windows to avoid the busiest traffic.")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="Mini traffic analytics app for I-94 westbound traffic")
    parser.add_argument("--debug", action="store_true", help="show detailed DEBUG messages")
    sub = parser.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="traffic and weather for one hour")
    q.add_argument("date", help="date as YYYY-MM-DD")
    q.add_argument("time", help="time as HH:MM")

    sub.add_parser("busiest", help="the 5 busiest hours of the day")
    sub.add_parser("compare", help="weekday vs weekend traffic")

    r = sub.add_parser("recommend", help="quietest travel times")
    r.add_argument("day_type", choices=["weekday", "weekend"])
    return parser


def main():
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
        force=True,
    )
    arguments = {k: v for k, v in vars(args).items() if k not in ("command", "debug")}
    logger.info(f"Command invoked: {args.command} with arguments {arguments}")

    try:
        df = load_data()
    except FileNotFoundError:
        logger.error(f"File not found: {FEATURES_FILE.name}. Run feature_engineering.py first", exc_info=True)
        sys.exit(1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.error(f"File could not be read: {FEATURES_FILE.name}", exc_info=True)
        sys.exit(1)

    if args.command == "query":
        status = cmd_query(df, args.date, args.time)
    elif args.command == "busiest":
        status = cmd_busiest(df)
    elif args.command == "compare":
        status = cmd_compare(df)
    else:
        status = cmd_recommend(df, args.day_type)
    sys.exit(status)


if __name__ == "__main__":
    main()

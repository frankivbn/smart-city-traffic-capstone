# Part 2, Task 3: Visualise traffic patterns
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

FOLDER = Path(__file__).resolve().parent
FEATURES_FILE = FOLDER / "traffic_features.csv"
FIGURES_FOLDER = FOLDER / "figures"
LOG_FILE = FOLDER / "pipeline.log"


def save_figure(filename):
    FIGURES_FOLDER.mkdir(exist_ok=True)
    path = FIGURES_FOLDER / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Figure saved: {path.relative_to(FOLDER).as_posix()}")


def plot_weekday_vs_weekend(df):
    by_hour = df.groupby(["hour", "is_weekend"])["traffic_volume"].mean().unstack()
    plt.figure(figsize=(10, 5))
    plt.plot(by_hour.index, by_hour[0], label="Weekday", marker="o")
    plt.plot(by_hour.index, by_hour[1], label="Weekend", marker="o")
    plt.title("Average Traffic Volume by Hour: Weekday vs Weekend")
    plt.xlabel("Hour of day")
    plt.ylabel("Average vehicles per hour")
    plt.xticks(range(0, 24))
    plt.legend()
    plt.grid(alpha=0.3)
    save_figure("weekday_vs_weekend.png")


def plot_congestion_by_hour(df):
    order = ["Low", "Medium", "High", "Severe"]
    share = pd.crosstab(df["hour"], df["congestion_category"], normalize="index")[order] * 100
    share.plot(kind="bar", stacked=True, figsize=(10, 5),
               color=["#9ecae1", "#6baed6", "#fd8d3c", "#d94801"])
    plt.title("Congestion Category by Hour of Day")
    plt.xlabel("Hour of day")
    plt.ylabel("Share of hours (%)")
    plt.legend(title="Category", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.xticks(rotation=0)
    plt.tight_layout()
    save_figure("congestion_by_hour.png")


def plot_traffic_distribution(df):
    plt.figure(figsize=(10, 5))
    plt.hist(df["traffic_volume"], bins=40, color="#6baed6", edgecolor="white")
    plt.axvline(df["traffic_volume"].mean(), color="#d94801", linestyle="--", label="Mean")
    plt.axvline(df["traffic_volume"].median(), color="black", linestyle=":", label="Median")
    plt.title("Distribution of Hourly Traffic Volume")
    plt.xlabel("Vehicles per hour")
    plt.ylabel("Number of hours")
    plt.legend()
    save_figure("traffic_distribution.png")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
        force=True,
    )
    try:
        df = pd.read_csv(FEATURES_FILE, keep_default_na=False, parse_dates=["date_time"])
        logger.info(f"Features loaded: {df.shape[0]} rows and {df.shape[1]} columns")
        plot_weekday_vs_weekend(df)
        plot_congestion_by_hour(df)
        plot_traffic_distribution(df)
        logger.info("All 3 figures created")
    except FileNotFoundError:
        logger.error(f"File not found: {FEATURES_FILE.name}. Run feature_engineering.py first", exc_info=True)
        sys.exit(1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.error(f"File could not be read: {FEATURES_FILE.name}", exc_info=True)
        sys.exit(1)
    except Exception:
        logger.error("Visualisation could not complete", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

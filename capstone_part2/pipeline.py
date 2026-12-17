# Part 2, Task 1: Load, validate and clean the Metro Interstate Traffic Volume dataset
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

FOLDER = Path(__file__).resolve().parent
RAW_FILE = FOLDER / "Metro_Interstate_Traffic_Volume.csv"
CLEAN_FILE = FOLDER / "traffic_clean.csv"
LOG_FILE = FOLDER / "pipeline.log"

EXPECTED_COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
                    "weather_main", "weather_description", "date_time", "traffic_volume"]


def load_data(file_path):
    df = pd.read_csv(file_path, keep_default_na=False)
    logger.info(f"Data loaded: {df.shape[0]} rows and {df.shape[1]} columns")
    return df


def validate_schema(df):
    missing_columns = []
    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            missing_columns.append(column)

    if missing_columns:
        raise ValueError(f"Schema validation failed. Missing columns: {missing_columns}")
    logger.info(f"Schema validation passed. All {len(EXPECTED_COLUMNS)} columns are present")


def standardise_text(df):
    for column in ["weather_description"]:
        cleaned = df[column].str.lower().str.strip()
        rows_changed = (cleaned != df[column]).sum()
        df[column] = cleaned
        if rows_changed > 0:
            logger.warning(f"Standardised capitalisation/spacing in {column}: {rows_changed} rows modified")
        else:
            logger.info(f"Text check passed for {column}. No changes needed")
    return df


def parse_dates(df):
    df["date_time"] = pd.to_datetime(df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    invalid_dates = df["date_time"].isna().sum()

    if invalid_dates > 0:
        df = df.dropna(subset=["date_time"])
        logger.warning(f"Dropped {invalid_dates} rows with invalid date_time values")
    else:
        logger.info("Date validation passed. No invalid date_time values found")
    return df


def remove_duplicates(df):
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before - len(df)

    if duplicates_removed > 0:
        logger.warning(f"Dropped {duplicates_removed} rows: exact duplicates")
    else:
        logger.info("Duplicate check passed. No duplicate rows found")
    return df


def impute_by_month(df, column, bad, reason):
    if not bad.any():
        logger.info(f"Value check passed for {column}. No {reason} found")
        return df

    month = df["date_time"].dt.month
    for m in month[bad].unique():
        good_rows = (month == m) & ~bad
        bad_rows = (month == m) & bad
        median = df.loc[good_rows, column].median()
        df.loc[bad_rows, column] = median
        logger.warning(f"Imputed {bad_rows.sum()} rows in month {m}: {reason} in {column} replaced with monthly median of {median:.2f}")
    return df


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="w")],
        force=True,
    )

    try:
        df = load_data(RAW_FILE)
        validate_schema(df)
        df = standardise_text(df)
        df = parse_dates(df)
        df = remove_duplicates(df)
        df = impute_by_month(df, "temp", df["temp"] <= 0, "impossible temperature (0K or below)")
        df = impute_by_month(df, "rain_1h", df["rain_1h"] > 9000, "implausible rainfall (over 9,000mm)")
        df.to_csv(CLEAN_FILE, index=False)
        logger.info(f"Clean data saved to {CLEAN_FILE.name}: {df.shape[0]} rows and {df.shape[1]} columns")
    except FileNotFoundError:
        logger.error(f"File not found: {RAW_FILE.name}", exc_info=True)
        sys.exit(1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError):
        logger.error(f"File could not be read: {RAW_FILE.name}", exc_info=True)
        sys.exit(1)
    except Exception:
        logger.error("Pipeline could not complete", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

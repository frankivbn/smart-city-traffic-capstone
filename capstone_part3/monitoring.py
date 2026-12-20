"""Tasks 6.4 and 6.5: Simulated model monitoring and alerting for the champion traffic-volume model.

Run from the capstone_part3 folder:  python monitoring.py normal | storm | sensor_fault
"""
import argparse
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_URI = "models:/traffic-volume-regressor@champion"
DATA_FILE = "traffic_features.csv"
LOG_FILE = "monitoring.log"
HISTORY_FILE = "monitoring_history.csv"
BATCH_SIZE = 1000
MAE_RATIO_LIMIT = 1.5      # alert if live error is more than 1.5 times the baseline error
FEATURE_SHIFT_LIMIT = 0.5  # alert if a feature's average moves by more than 0.5 standard deviations
MONITORED_FEATURES = ["temp_scaled", "clouds_all_scaled", "is_low_visibility"]
WEATHER_COLUMNS_NOT_SNOW = ["weather_Clear", "weather_Clouds", "weather_Drizzle", "weather_Fog", "weather_Haze",
                            "weather_Mist", "weather_Rain", "weather_Smoke", "weather_Squall", "weather_Thunderstorm"]
SCENARIOS = {
    "normal": "unchanged batch of unseen hours",
    "storm": "winter storm: colder, snowing, and 35% less traffic than the model expects",
    "sensor_fault": "temperature sensor stuck at its lowest value",
}


def load_split(model):
    df = pd.read_csv(DATA_FILE, parse_dates=["date_time"], keep_default_na=False)
    df["date"] = df["date_time"].dt.date
    holiday_dates = set(df.loc[df["holiday"] != "None", "date"])
    df["is_holiday"] = df["date"].isin(holiday_dates).astype(int)
    X = df[list(model.feature_names_in_)]
    y = df["traffic_volume"]
    logger.info("Loaded %d rows from %s", len(df), DATA_FILE)
    return train_test_split(X, y, test_size=0.2, random_state=42)


def make_live_batch(scenario, X_test, y_test):
    idx = X_test.sample(BATCH_SIZE, random_state=7).index
    X_live, y_live = X_test.loc[idx].copy(), y_test.loc[idx].copy()
    if scenario == "storm":
        X_live["temp_scaled"] = (X_live["temp_scaled"] - 0.3).clip(lower=0)
        X_live["clouds_all_scaled"] = 1.0
        for column in WEATHER_COLUMNS_NOT_SNOW:
            if column in X_live:
                X_live[column] = 0
        X_live["weather_Snow"] = 1
        X_live["is_snowing"] = 1
        X_live["is_low_visibility"] = 1
        y_live = y_live * 0.65
    elif scenario == "sensor_fault":
        X_live["temp_scaled"] = 0.0
    logger.info("Built live batch: scenario=%s rows=%d", scenario, len(X_live))
    return X_live, y_live


def check_error_drift(model, X_live, y_live, baseline_mae):
    live_mae = mean_absolute_error(y_live, model.predict(X_live))
    ratio = live_mae / baseline_mae
    return {"name": "Prediction error (MAE)", "value": live_mae, "ratio": ratio, "ok": ratio <= MAE_RATIO_LIMIT,
            "text": f"MAE {live_mae:.1f} vs baseline {baseline_mae:.1f} (ratio {ratio:.2f}, limit {MAE_RATIO_LIMIT})"}


def check_feature_drift(X_train, X_live):
    results = []
    for feature in MONITORED_FEATURES:
        std = X_train[feature].std()
        shift = abs(X_live[feature].mean() - X_train[feature].mean()) / std if std > 0 else 0.0
        results.append({"name": f"Feature drift: {feature}", "value": shift, "ok": shift <= FEATURE_SHIFT_LIMIT,
                        "text": f"average moved {shift:.2f} standard deviations (limit {FEATURE_SHIFT_LIMIT})"})
    return results


def save_history(scenario, checks, status):
    new_file = not Path(HISTORY_FILE).exists()
    with open(HISTORY_FILE, "a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["timestamp", "scenario", "mae_ratio", "max_feature_shift", "status"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), scenario, round(checks[0]["ratio"], 2),
                         round(max(c["value"] for c in checks[1:]), 2), status])
    logger.info("Saved result to %s", HISTORY_FILE)


def run_monitoring(scenario):
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(MODEL_URI)
    logger.info("Loaded champion model from the MLflow registry")
    X_train, X_test, y_train, y_test = load_split(model)
    baseline_mae = mean_absolute_error(y_test, model.predict(X_test))
    logger.info("Baseline MAE on the full test set: %.1f", baseline_mae)

    X_live, y_live = make_live_batch(scenario, X_test, y_test)
    checks = [check_error_drift(model, X_live, y_live, baseline_mae)] + check_feature_drift(X_train, X_live)
    for check in checks:
        if check["ok"]:
            logger.info("PASS %s: %s", check["name"], check["text"])
        else:
            logger.warning("ALERT %s: %s", check["name"], check["text"])
    status = "PASS" if all(check["ok"] for check in checks) else "ALERT"
    if status == "ALERT":
        logger.warning("Monitoring alert triggered for scenario '%s'", scenario)
    save_history(scenario, checks, status)
    return checks, status


def print_report(scenario, checks, status):
    print(f"\nMonitoring report - scenario: {scenario} ({SCENARIOS[scenario]})")
    for check in checks:
        print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}: {check['text']}")
    print("STATUS:", "PASS / Normal" if status == "PASS" else "ALERT / Requires investigation")


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Simulate monitoring of the champion traffic model.")
    parser.add_argument("scenario", choices=list(SCENARIOS), help="which simulated live batch to check")
    args = parser.parse_args(argv)
    setup_logging()
    logger.info("Command: monitoring scenario=%s", args.scenario)
    try:
        checks, status = run_monitoring(args.scenario)
    except FileNotFoundError as exc:
        logger.error("Required file not found: %s. Run this from the capstone_part3 folder.", exc)
        return 2
    except MlflowException as exc:
        logger.error("Could not load the champion model from MLflow: %s", exc)
        return 2
    print_report(args.scenario, checks, status)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

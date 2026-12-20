"""Task 6.3: Deployment mock-up. A small FastAPI service that serves the champion traffic-volume model.

Run from the capstone_part3 folder:  python deploy_app.py
Then open http://127.0.0.1:8000/docs in a browser to try it.
"""
import logging
import math
import sys
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "traffic-volume-regressor"
MODEL_ALIAS = "champion"
FEATURES_FILE = "traffic_features.csv"
LOG_FILE = "deployment.log"
KELVIN = 273.15
LOW_VISIBILITY = ["Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]
# Quartiles of traffic_volume from training (Task 2): Low <= Q1 < Medium <= Q2 < High <= Q3 < Severe
CONGESTION_BREAKS = [(1192.5, "Low"), (3379.0, "Medium"), (4933.0, "High")]

WeatherType = Literal["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow", "Squall", "Thunderstorm"]

state = {}


class PredictionRequest(BaseModel):
    hour: int = Field(ge=0, le=23, description="Hour of day, 0 to 23", examples=[8])
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday ... 6 = Sunday", examples=[1])
    weather: WeatherType = Field(description="Main weather type", examples=["Clear"])
    temperature_c: float = Field(ge=-45, le=45, description="Air temperature in degrees Celsius", examples=[12.0])
    clouds_percent: int = Field(ge=0, le=100, description="Cloud cover in percent", examples=[40])
    is_holiday: bool = Field(default=False, description="True if the date is a public holiday")


class PredictionResponse(BaseModel):
    predicted_traffic_volume: int
    congestion_level: str
    model_name: str
    model_version: str


def congestion_level(volume):
    for upper, label in CONGESTION_BREAKS:
        if volume <= upper:
            return label
    return "Severe"


def load_scaling_ranges(path):
    # The model was trained on min-max scaled temperature and cloud cover, so use the same ranges here
    data = pd.read_csv(path, usecols=["temp", "clouds_all"], keep_default_na=False)
    return {"temp": (data["temp"].min(), data["temp"].max()),
            "clouds": (data["clouds_all"].min(), data["clouds_all"].max())}


def load_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.sklearn.load_model(uri)
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    logger.info("Loaded %s version %s (alias %s)", MODEL_NAME, version, MODEL_ALIAS)
    return model, str(version)


def build_features(request, feature_names, ranges):
    row = dict.fromkeys(feature_names, 0)
    temp_k = request.temperature_c + KELVIN
    t_min, t_max = ranges["temp"]
    c_min, c_max = ranges["clouds"]
    angle_hour = 2 * math.pi * request.hour / 24
    angle_day = 2 * math.pi * request.day_of_week / 7
    row.update({
        "hour_sin": math.sin(angle_hour), "hour_cos": math.cos(angle_hour),
        "day_sin": math.sin(angle_day), "day_cos": math.cos(angle_day),
        "is_weekend": int(request.day_of_week >= 5), "is_holiday": int(request.is_holiday),
        "temp_scaled": (temp_k - t_min) / (t_max - t_min),
        "clouds_all_scaled": (request.clouds_percent - c_min) / (c_max - c_min),
        "is_raining": int(request.weather == "Rain"), "is_snowing": int(request.weather == "Snow"),
        "is_low_visibility": int(request.weather in LOW_VISIBILITY),
        f"weather_{request.weather}": 1,
    })
    return pd.DataFrame([row])[feature_names]


@asynccontextmanager
async def lifespan(app):
    try:
        model, version = load_model()
        state.update(model=model, version=version, ranges=load_scaling_ranges(FEATURES_FILE))
    except Exception:
        logger.exception("Could not start: model or data files not found. Run this from the capstone_part3 folder.")
        raise
    yield
    state.clear()


app = FastAPI(title="Traffic volume prediction service", lifespan=lifespan)


@app.get("/health")
def health():
    logger.info("Health check")
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": state["version"]}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    logger.info("Prediction request: %s", request.model_dump())
    model = state["model"]
    try:
        features = build_features(request, list(model.feature_names_in_), state["ranges"])
        volume = max(0, round(float(model.predict(features)[0])))
    except Exception as exc:
        logger.error("Prediction failed: %s", exc)
        raise HTTPException(status_code=500, detail="Prediction failed, see deployment.log") from exc
    level = congestion_level(volume)
    logger.info("Predicted %d vehicles per hour (%s)", volume, level)
    return PredictionResponse(predicted_traffic_volume=volume, congestion_level=level,
                              model_name=MODEL_NAME, model_version=state["version"])


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(LOG_FILE, mode="a")],
    )
    logger.info("Starting traffic prediction service")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_config=None)


if __name__ == "__main__":
    sys.exit(main())

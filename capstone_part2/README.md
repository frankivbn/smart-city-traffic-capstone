# Capstone Part 2: Traffic Analytics Pipeline

A reproducible Python workflow for the Metro Interstate Traffic Volume dataset (westbound I-94 near Minneapolis-St Paul, hourly records from 2012 to 2018). It loads and validates the raw data, cleans it, engineers features, creates visualisations and provides a small command-line app.

## Project structure

```text
capstone_part2/
├── Metro_Interstate_Traffic_Volume.csv   Raw dataset (input)
├── pipeline.py                           Task 1: load, validate and clean
├── feature_engineering.py                Task 2: create ML-ready features
├── visualizations.py                     Task 3: save figures
├── traffic_app.py                        Task 4: command-line app
├── traffic_clean.csv                     Output of pipeline.py
├── traffic_features.csv                  Output of feature_engineering.py
├── figures/                              Output of visualizations.py
├── pipeline.log                          Log of all runs
└── README.md
```

## Requirements

Python 3.9 or later with `pandas`, `numpy` and `matplotlib`:

```text
pip install pandas numpy matplotlib
```

## How to run

Run the scripts **in this order**, from inside the `capstone_part2` folder. Each script uses the output of the one before it.

```text
python pipeline.py
python feature_engineering.py
python visualizations.py
```

| Script | Reads | Creates |
|---|---|---|
| `pipeline.py` | `Metro_Interstate_Traffic_Volume.csv` | `traffic_clean.csv` |
| `feature_engineering.py` | `traffic_clean.csv` | `traffic_features.csv` |
| `visualizations.py` | `traffic_features.csv` | three PNG files in `figures/` |

To see the extra DEBUG messages (intermediate values such as the quartile thresholds), run `python feature_engineering.py --debug`.

## What each stage does

**pipeline.py**
- Loads the raw CSV with error handling
- Validates that all 9 expected columns are present
- Standardises text (lowercase `weather_description`)
- Parses and validates `date_time`
- Removes exact duplicate rows
- Replaces impossible temperatures (0 K) and implausible rainfall (over 9,000 mm) with the median for the same month

**feature_engineering.py**
- Time: hour, day of week, weekend indicator, cyclical (sine/cosine) encodings of hour and day of week
- Weather: one-hot encoding of `weather_main`, plus rain, snow and low-visibility indicators
- Numeric: min-max scaled `temp` and `clouds_all`
- Target: `congestion_category` (Low, Medium, High, Severe), based on the quartiles of `traffic_volume`. Low is up to Q1, Medium up to the median, High up to Q3 and Severe above Q3.

**visualizations.py** saves three figures to `figures/`: weekday vs weekend traffic by hour, congestion category by hour, and the distribution of hourly traffic volume.

## Mini application

```text
python traffic_app.py query 2017-06-09 16:00     Traffic, congestion and weather for one hour
python traffic_app.py busiest                    The 5 busiest hours of the day
python traffic_app.py compare                    Weekday vs weekend traffic
python traffic_app.py recommend weekday          The quietest daytime hours (or: weekend)
python traffic_app.py --debug busiest            Show DEBUG messages
```

Invalid input, such as a malformed date, produces a clear ERROR message instead of a traceback.

## Logging configuration

- Every module creates its own logger with `logging.getLogger(__name__)`.
- Handlers are configured only in each script's `main()` function (the entry point).
- Logs are written to **both the console and `pipeline.log`**, in the same folder as the scripts.
- `pipeline.py` overwrites `pipeline.log` each time it runs. The other scripts append to it, so the file shows the full run in order.
- Format: `timestamp | level | module | message`

| Level | Meaning | Examples in this project |
|---|---|---|
| DEBUG | Detailed values for troubleshooting. Only shown with `--debug`. | Quartile thresholds, scaling minimum and maximum |
| INFO | Normal milestones | Data loaded (with rows and columns), schema check passed, figure saved, command invoked |
| WARNING | Unexpected but recoverable. Data was changed. | Rows dropped as duplicates, values imputed, text standardised |
| ERROR | A problem that stops the step | File not found, invalid date entered in the app |

`print()` is used only in `traffic_app.py`, to show answers to the user.

## Assumptions and limitations

- Some hours appear more than once because several weather conditions were recorded. They are kept, as each row holds a valid weather label.
- The data covers one location, and some periods have gaps in coverage.
- `is_low_visibility` is a judgement based on weather type (fog, haze, mist, rain, smoke, snow, squall and thunderstorm), not a measured visibility.
- Congestion categories are relative (quartiles), so they describe how busy an hour is compared with other hours, not an absolute level of congestion.

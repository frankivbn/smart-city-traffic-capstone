# Smart City Traffic Capstone

NUS SoC AMLDS capstone project. The project analyses hourly traffic on the I-94 westbound near Minneapolis-St Paul, using the Metro Interstate Traffic Volume dataset (48,204 records, October 2012 to September 2018). It combines traffic volume with weather, temperature and holiday information.

The work is in three parts that build on each other. Each part has its own folder, README and report.

| Part | Folder | Topic | Main report |
|---|---|---|---|
| 1 | `capstone_part1` | Data Analytics: SQL, statistics, probability, Power BI | `Part1_Data_Analytics_Insights_Report.pdf` (summary) and `Part1_Capstone_Report.pdf` (full analysis) |
| 2 | `capstone_part2` | Python: reproducible data pipeline, feature engineering, visualisation, command-line app | `Part 2 Report Traffic Analytics Pipeline.pdf` |
| 3 | `capstone_part3` | Machine Learning and AI: models, MLflow, deployment, monitoring, responsible AI | `Part3_Capstone_Report.pdf` and `Part3_Bias_and_Fairness_Report.pdf` |

## How the parts connect

1. **Part 1** explores the data and finds the main patterns: traffic depends strongly on the time of day, and only weakly on temperature.
2. **Part 2** turns that exploration into a repeatable Python pipeline. It cleans the data (48,204 raw rows become 48,187 after cleaning) and creates the model-ready features in `traffic_features.csv`.
3. **Part 3** reads `traffic_features.csv` and builds predictive models, tracks and deploys them, and checks them for bias and fairness.

## What is in each folder

### Part 1: `capstone_part1`

| File | Purpose |
|---|---|
| `capstonepart1_queries.sql` | SQL queries for annual trends and holiday temperatures |
| `NUScapstone_part1.pbix` | Power BI dashboard (open with Power BI Desktop) |
| `Part1_Data_Analytics_Insights_Report.pdf` | 2-page summary for the mobility team |
| `Part1_Capstone_Report.pdf` | Full working for the SQL, statistics, probability and dashboard tasks |

Main findings: average traffic is 3,260 vehicles per hour and highly variable. The evening peak is at 16:00 and the quietest hours are 02:00 to 03:00. Temperature has a very weak link to traffic (r = 0.13). The odds of congestion are about 26% lower in clear than in cloudy weather.

### Part 2: `capstone_part2`

| File | Purpose |
|---|---|
| `pipeline.py` | Data pipeline with logging (clean and validate the data) |
| `feature_engineering.py` | Builds the model-ready features |
| `visualizations.py` | Creates the charts saved in `figures` |
| `traffic_app.py` | Command-line traffic analytics app |
| `traffic_clean.csv`, `traffic_features.csv` | Cleaned data and engineered features |
| `pipeline.log` | Log from a pipeline run |
| `pipeline_practice.ipynb` | Practice notebook |
| `Part 2 Report Traffic Analytics Pipeline.pdf` | Part 2 report |

See `capstone_part2/README.md` for how to run these.

### Part 3: `capstone_part3`

Seven tasks: supervised models, unsupervised learning, deep learning with SHAP, MLflow experiment tracking, a recommendation tool, MLOps (model registry, FastAPI deployment, drift monitoring) and responsible AI. See `capstone_part3/README.md` for the full file list and how to run each script.

Main findings:
- Time of day is the strongest driver of traffic. A random forest predicts hourly volume to within about 250 vehicles (R² 0.956); a neural network was no better.
- The deployed model is registered in MLflow as `traffic-volume-regressor` with the alias `champion`.
- The monitoring script raises an alert for a simulated storm and for a faulty temperature sensor, and passes a normal batch.

**Important note on accident data.** No real accident dataset was provided or sourced. Where an accident-related target was needed, a documented proxy label was used: an hour is "high risk" when traffic is high and the weather is poor or visibility is low. The high classification scores therefore reflect how the label was built and do not prove that accidents can be predicted. The Bias and Fairness Report explains this in detail.

## Reproducing the work

1. Install Python (Anaconda is fine) with the libraries named in each part's README.
2. Run Part 2 first, so that `traffic_features.csv` exists.
3. Run the Part 3 notebooks and scripts in the order given in `capstone_part3/README.md`.
4. MLflow stores absolute file paths, so the saved models load only on the computer that created them. To rebuild them, delete `mlflow.db` and `mlruns` in `capstone_part3` and rerun `part3_mlflow.ipynb`.

## Limitations

The data covers one sensor on one road, some periods are missing (including August 2014 to June 2015), and no real accident records were used. Results describe past traffic and cannot guarantee what happens on a particular future day.

# Part 3: Machine Learning and AI - Smart City Traffic

This folder holds the Part 3 work of the NUS SoC AMLDS capstone. It builds on the cleaned and feature-engineered
traffic data from Part 2 (`capstone_part2`) and covers supervised and unsupervised models, deep learning with
explainability, experiment tracking with MLflow, a travel-timing recommendation system, a deployment and monitoring
simulation, and a responsible-AI review.

## Data and the accident dataset

- **Data:** Metro Interstate Traffic Volume, I-94 westbound between Minneapolis and St Paul (October 2012 to
  September 2018). 48,204 raw rows become 48,187 after cleaning. `traffic_features.csv` is the output of the Part 2
  pipeline (33 columns) and is the input to everything here.
- **No real accident dataset was sourced.** None was provided with the capstone and none was added. Wherever an
  accident-related target is needed, a **documented proxy label** is used instead:
  - `high_risk = 1` when congestion is High or Severe (traffic volume above the median, 3,379 vehicles per hour)
    **and** the weather is Thunderstorm, Snow, Squall or Fog, or is a low-visibility type (Fog, Haze, Mist, Rain,
    Smoke, Snow, Squall, Thunderstorm).
  - This marks 8,353 hours (17.3%). It is **not** a measure of real accidents. The bias and fairness report explains
    why: the label is zero by construction in clear weather and equals "busy traffic" in bad weather, so high
    classification scores show that the models re-learned our rule, not that they can predict crashes.

## Project structure

| File | Task | What it does |
|---|---|---|
| `part3_supervised_models.ipynb` | 1 and 2 | Regression (linear, random forest) and classification (logistic regression, random forest) on the proxy label; K-means clustering of traffic conditions; association rules (Apriori) |
| `part3_deep_learning.ipynb` | 3 | Keras neural network for traffic volume, explained with SHAP |
| `part3_mlflow.ipynb` | 4 and 6.1/6.2 | MLflow experiment tracking, model registry versions and the `champion` alias |
| `mlflow.db`, `mlruns/` | 4 and 6.2 | The MLflow logs (experiments, runs, parameters, metrics, saved models) |
| `part3_recommendation.ipynb` | 5 | Builds the lookup table and recommendation sentences step by step |
| `recommendation.py` | 5 | Command-line recommendation tool with logging |
| `deploy_app.py` | 6.3 | FastAPI service that serves the `champion` model |
| `monitoring.py` | 6.4 and 6.5 | Simulated drift monitoring with PASS / ALERT status |
| `part3_responsible_ai.ipynb` | 7 | Coverage, error breakdown, proxy-label test and resource measurements |
| `traffic_features.csv` | all | Feature-engineered data from Part 2 |
| `recommendation.log`, `deployment.log`, `monitoring.log`, `monitoring_history.csv` | 5 and 6 | Logs and results produced by the scripts |
| `Part3_Capstone_Report.pdf` | all | Final capstone report: methodology and findings for every task |
| `Part3_Bias_and_Fairness_Report.pdf` | 7 | Bias and fairness report |

## How to run

**Environment:** Python 3 (Anaconda) with pandas, scikit-learn, mlxtend, tensorflow/keras, shap, matplotlib, mlflow,
fastapi and uvicorn. Versions used when this was built: pandas 2.3.3, numpy 2.3.5, scikit-learn 1.10.0,
TensorFlow 2.21.0, Keras 3.15.1, SHAP 0.54.1, MLflow 3.18.0, FastAPI 0.165.0, uvicorn 0.54.0.

Run every command from inside this folder (`capstone_part3`). All random choices use `random_state=42`, and the
train/test split is 80/20.

1. **Notebooks:** open them in Jupyter and run the cells in order. `part3_mlflow.ipynb` creates the MLflow logs and
   registers the models, so run it before `deploy_app.py`, `monitoring.py` or `part3_responsible_ai.ipynb`.
2. **Recommendation tool:**
   ```
   python recommendation.py weekday good
   python recommendation.py weekend poor --length 3
   ```
3. **Deployment mock-up:** `python deploy_app.py`, then open http://127.0.0.1:8000/docs and try `POST /predict`.
4. **Monitoring:** `python monitoring.py normal`, `storm` or `sensor_fault`. The exit code is 0 for PASS and 1 for ALERT.
5. **MLflow dashboard:** `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://127.0.0.1:5000.

### Important note on the MLflow files

MLflow stores the **full path of each saved model file** in `mlflow.db`. The committed database therefore points to
the folder on the computer where it was created, so the models can be loaded only from that computer. The recorded
experiments, parameters and metrics are still readable. To use `deploy_app.py`, `monitoring.py` or the model
sections of the notebooks on another machine, delete `mlflow.db` and `mlruns/`, then run `part3_mlflow.ipynb` from
top to bottom to recreate the experiments, registered versions and `champion` alias there.

## Logging configuration

Every script uses `logging.getLogger(__name__)`. Handlers are configured only in each script's `main()` function,
and each writes to the **console and a log file** (appended on every run).

| Script | Log file |
|---|---|
| `recommendation.py` | `recommendation.log` |
| `deploy_app.py` | `deployment.log` |
| `monitoring.py` | `monitoring.log` |

| Level | Used for |
|---|---|
| INFO | Normal milestones: the command and its arguments, data loaded, model loaded, a recommendation or prediction made, a result saved |
| WARNING | Recoverable but noteworthy events: a recommendation based on a thin sample, a monitoring alert being triggered |
| ERROR | Invalid input or a missing file or model, reported as a clear message instead of a traceback |
| DEBUG | Extra detail, switched on with `--debug` in `recommendation.py` |

`print()` is used only for output meant for the person using the tool (the recommendation sentence and the monitoring
report). The notebooks use `print()` to show results while exploring.

## Key results

| Task | Result |
|---|---|
| Regression (test set) | Linear regression MAE 832.5, R² 0.714. Random forest MAE 245.6, R² 0.959. Neural network MAE 275.4, R² 0.952 |
| Classification (proxy label) | Logistic regression F1 0.920. Random forest F1 0.947. Scores are high because the label is built from the same inputs |
| Champion model | Random forest with at least 20 rows per leaf (registry version 2): MAE 250.9, R² 0.956, 4.7 MB against 66.3 MB for the unrestricted forest |
| Recommendation | Weekdays: travel 10:00 to 12:00. Weekends: 07:00 to 09:00 |
| Monitoring | Normal batch passes. Winter-storm and sensor-fault batches trigger alerts |

## Limitations

Historical averages cannot promise future traffic. The data covers one sensor on one road, with gaps in 2012, 2014 and
2015 and almost no examples of some weather types (4 squall rows). The random train/test split makes the test easier
than real forecasting. The monitoring data is simulated. See the bias and fairness report for details.

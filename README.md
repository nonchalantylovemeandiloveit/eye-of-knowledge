# Eye of Knowledge

**A student-performance analysis and machine-learning desktop application built with Python.**

Eye of Knowledge is an educational project that explores the UCI Student Performance dataset. It provides data inspection, exploratory analysis, visualizations, regression-model comparisons, and an experimental interface for estimating final grades.

> **Responsible use:** This is an educational research project, not a validated assessment system. Its predictions must not be used to grade, rank, admit, punish, or make other high-impact decisions about students.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Project](https://img.shields.io/badge/Project-Educational%20research-informational)](#)

---

## Project at a glance

- **Purpose:** explore student-performance data and experiment with grade prediction.
- **Dataset:** UCI Student Performance — Mathematics (`student-mat.csv`).
- **Models compared:** Linear Regression, Random Forest, and Gradient Boosting.
- **Interface:** Python desktop application built with Tkinter.
- **Evaluation:** held-out test data, cross-validation, MAE, RMSE, and R².
- **Tests:** automated `unittest` suite and a GitHub Actions workflow.

## Preview

### Final-grade distribution
![Final grade distribution](docs/images/1_g3_distribution.png)

### Regression-model comparison
![Model comparison](docs/images/4_model_comparison.png)

## Features

- Desktop interface with a full-screen animated introduction.
- Full-screen application on launch; press **F11** to toggle and **Esc** to leave full screen.
- Manual dataset loading, summary statistics, and record preview.
- Exploratory data analysis with seven generated charts.
- Comparison of Linear Regression, Random Forest, and Gradient Boosting.
- Two prediction experiments: with and without earlier-period grades (`G1`, `G2`).
- Test-set metrics: MAE, RMSE, and R².
- Training-only cross-validation for model selection.
- Permutation feature importance on held-out data.
- Interactive grade estimates using a saved, versioned model bundle.
- Automated tests for data validation, reproducibility, model fitting, and prediction.
- GitHub Actions runs the test suite on Python 3.10–3.13 for pushes and pull requests.

## Dataset

The project uses the **Student Performance** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance), specifically `student-mat.csv` for Mathematics. The included file contains **395 records and 33 columns** and uses `;` as its separator.

The data represents two schools in Portugal. It is relatively small and should not be assumed to represent students in other countries, schools, subjects, or years.

If `data/student-mat.csv` is missing, the application attempts to download the original UCI archive. If automatic download fails, download the dataset manually and place `student-mat.csv` in the `data/` directory.

## Getting started

### Requirements

- Python 3.10 or newer
- A Python installation with Tkinter available (required for the desktop interface)

### Installation

```bash
# Create a virtual environment
python -m venv .venv

# Activate it — Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
python -m pip install -r requirements.txt

# Launch the application
python run.py
```

### Launch options

```bash
python run.py                 # animated intro, then desktop application
python run.py --skip-intro    # open the application directly
python run.py --intro-only    # play only the introduction
python run.py --cli           # run analysis in the terminal
python analysis.py             # same analysis entry point
```

Skip the introduction with **Esc**, **Space**, **Enter**, or a mouse click. If a graphical display is unavailable, the introduction is skipped automatically.

## Using the application

| Tab | What it does |
|---|---|
| **Data** | Manually load the dataset, inspect summary statistics, and preview records. |
| **Analysis** | Run the analysis pipeline and inspect model metrics and logs. |
| **Charts** | Browse and save generated visualizations. |
| **Predict** | Estimate a final grade using entered values and dataset-based defaults. |
| **Summary** | Read automatically generated conclusions and limitations. |

The dataset is **not loaded automatically** on startup. Open the **Data** tab and click **Load dataset** when you want to load the included file.

The prediction form starts blank. Blank fields use the training dataset's median for numeric variables or most frequent value for categorical variables. These defaults are a convenience for experimentation; they do not describe a real student.

## Methodology

1. **Data validation:** check required columns, duplicate or empty headers, numeric grade columns, and valid `G1`, `G2`, and `G3` ranges (0–20).
2. **Exploratory analysis:** inspect dataset dimensions, data types, missing values, grade distributions, and numeric correlations.
3. **Train/test split:** reserve 20% of records for final evaluation using `random_state=42`.
4. **Preprocessing:** impute missing values, scale numeric features, and one-hot encode categorical features. Preprocessing is kept inside each scikit-learn pipeline to avoid fitting transformations on held-out test data.
5. **Model selection:** compare three regression algorithms using shuffled 5-fold cross-validation on the training partition.
6. **Final evaluation:** evaluate selected models on the held-out test partition using MAE, RMSE, and R². Predictions are clipped to the valid grade range [0, 20] for evaluation and display.
7. **Interpretation:** calculate permutation importance on held-out records. Feature importance indicates how much a model relies on a feature; it does not establish cause and effect.

### Two prediction scenarios

- **Scenario A — with `G1` and `G2`:** includes earlier-period grades. This is a short-term forecasting experiment; earlier grades are strongly related to the final grade.
- **Scenario B — without `G1` and `G2`:** excludes earlier grades to explore how well other background and school-related variables predict the final grade.

## Evaluation results

The following results were generated using the included dataset and a fixed 80/20 train/test split. The selected model is chosen by mean cross-validation R², not by selecting the best-looking test result.

| Scenario | Selected model | Test R² | Test MAE | CV R² (mean ± std) |
|---|---|---:|---:|---:|
| A — with `G1` and `G2` | Random Forest | 0.577 | 1.83 | 0.459 ± 0.078 |
| B — without `G1` and `G2` | Random Forest | -0.157 | 3.08 | -0.116 ± 0.053 |

Scenario B's negative R² means that, on this particular test split, the model performed worse than a constant prediction based on the test-set mean. Scenario A is more useful for short-term prediction, but it relies heavily on previous grades. Neither result demonstrates that the model is suitable for real educational decisions.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover the included dataset, invalid current and previous grade rejection, reproducible splitting, pipeline training, both prediction modes, and rejection of unknown or invalid prediction inputs. GitHub Actions runs the suite on Python 3.10, 3.11, 3.12, and 3.13.

## Project structure

```text
run.py              Application entry point and CLI options
intro.py            Animated full-screen introduction
gui.py              Tkinter desktop interface
analysis.py         Data validation, EDA, modeling, evaluation, and predictions
requirements.txt    Python dependencies
data/               Included UCI student-mat.csv dataset
outputs/            Generated charts, metrics, and conclusions (created locally)
docs/images/        Selected preview charts for this README
tests/              Automated regression tests
models/             Locally generated model bundle (not committed)
```

## Reproducibility and generated files

Running the analysis creates charts, `outputs/model_comparison.csv`, and `outputs/conclusions.txt` locally. These generated results are intentionally not committed; only selected preview charts are kept in `docs/images/` for this README.

The analysis also creates `models/best_model.joblib` locally. The model bundle is excluded from Git because serialized scikit-learn objects can be incompatible across library versions. The bundle records its scikit-learn version; if the installed version differs, the application asks you to rerun the analysis to create a compatible local bundle.

## Limitations and responsible use

- The included dataset contains only 395 Mathematics records and is geographically limited.
- Observational correlations and permutation importance do not prove causation.
- The model may not generalize to other schools, countries, subjects, or future student groups.
- Some variables are sensitive or may act as proxies for sensitive circumstances; interpret them cautiously.
- Predictions are uncertain estimates, not actual grades or judgments about a student's ability.
- The application is intended for learning, experimentation, and supportive research only.

## Technologies

**Python** · **pandas** · **NumPy** · **scikit-learn** · **Matplotlib** · **Seaborn** · **Tkinter** · **unittest**

---

*An educational project for practicing data analysis, machine learning, software development, and reproducible experimentation.*

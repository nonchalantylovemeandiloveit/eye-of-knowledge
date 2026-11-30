# Eye of Knowledge

**A student-performance analysis and machine-learning desktop application.**

Eye of Knowledge explores the UCI Student Performance dataset, visualizes patterns in student grades, compares regression models, and provides an experimental grade-prediction interface. It is built with Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, and Tkinter.

> **Important:** This is an educational research project, not a validated assessment system. Predictions must not be used to grade, rank, admit, punish, or make other high-impact decisions about students.

## Preview

![Final grade distribution](docs/images/1_g3_distribution.png)

![Model comparison](docs/images/4_model_comparison.png)

## Features

- Desktop interface with a full-screen animated introduction.
- Full-screen application on launch; press **F11** to toggle and **Esc** to leave full screen.
- Dataset loading, summary statistics, and data preview.
- Exploratory analysis and seven generated charts.
- Comparison of Linear Regression, Random Forest, and Gradient Boosting.
- Two experiments: with and without earlier-period grades (`G1`, `G2`).
- Test-set metrics: MAE, RMSE, and R²; training-only cross-validation for model selection.
- Permutation feature importance on held-out data.
- Interactive grade estimate using a saved, versioned model bundle.
- Automated tests for data validation, reproducibility, model fitting, and prediction.
- GitHub Actions workflow runs the test suite on Python 3.10–3.13 for pushes and pull requests.

## Dataset

The project uses the **Student Performance** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance), specifically `student-mat.csv` (Mathematics subject; 395 records and 33 columns in the included file). The CSV uses `;` as its separator.

The dataset represents two schools in Portugal. It is relatively small and should not be assumed to represent students in other countries, schools, or years.

If `data/student-mat.csv` is missing, the application attempts to download the original UCI archive. If automatic download fails, download the dataset manually and place `student-mat.csv` in `data/`.

## Quick start

Python 3.10+ is recommended. On Windows, use a Python installation that includes Tkinter.

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv

# Windows PowerShell
.venv\\Scripts\\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Launch the application
python run.py
```

### Launch options

```bash
python run.py                 # animated intro, then full-screen desktop app
python run.py --skip-intro    # desktop app directly
python run.py --intro-only    # play only the intro
python run.py --cli           # run analysis in the terminal
python analysis.py             # same analysis entry point
```

Skip the intro with **Esc**, **Space**, **Enter**, or a mouse click. If a graphical display is unavailable, the intro is skipped automatically.

## Using the application

| Tab | Purpose |
|---|---|
| Data | Manually load the dataset, inspect summary statistics, and preview records. The app does not load it automatically on startup. |
| Analysis | Run the analysis pipeline and inspect model metrics and logs |
| Charts | Browse and save the generated visualizations |
| Predict | Estimate a final grade using entered values and dataset-based defaults |
| Summary | Read the automatically generated conclusions and limitations |

The prediction form starts blank; no sample student profile is silently inserted. Enter the fields you want to test. Blank fields use the training dataset's median (numeric fields) or most frequent value (categorical fields). This is a convenience for experimentation, not a claim that those defaults describe a real student. On the Data tab, click **Load dataset** when you want to load the included `student-mat.csv`; the app does not load records automatically at startup.

## Methodology

1. **Data validation:** check required columns, duplicate/empty headers, numeric grade columns, and valid `G1`, `G2`, and `G3` ranges (0–20).
2. **Exploratory data analysis:** inspect dimensions, data types, missing values, grade distribution, and numeric correlations.
3. **Train/test split:** reserve 20% of the records for final evaluation using `random_state=42`.
4. **Preprocessing:** impute missing numeric/categorical values, scale numeric features, and one-hot encode categorical features. Preprocessing is inside each scikit-learn pipeline, so it is fitted independently within each cross-validation fold and cannot learn from the held-out test set.
5. **Model selection:** compare Linear Regression, Random Forest, and Gradient Boosting using shuffled 5-fold cross-validation on the training partition.
6. **Final evaluation:** evaluate the selected models on the held-out test partition using MAE, RMSE, and R². Predictions are clipped to the valid grade range [0, 20] for evaluation and display.
7. **Interpretation:** calculate permutation importance on held-out records. Importance indicates how much a model relies on a feature; it does not establish cause and effect.

### Two scenarios

- **Scenario A — with G1 and G2:** includes earlier-period grades. This is a short-term forecasting experiment; earlier grades are strongly related to the final grade.
- **Scenario B — without G1 and G2:** excludes earlier grades to explore how well other background and school-related variables predict the final grade.

## Latest results

Results below were generated from the included dataset with the fixed 80/20 split. The model shown is selected by the mean cross-validation R², not by choosing the best-looking test result.

| Scenario | Selected model | Test R² | Test MAE | CV R² mean ± std |
|---|---|---:|---:|---:|
| A — with G1 and G2 | Random Forest | 0.577 | 1.83 | 0.459 ± 0.078 |
| B — without G1 and G2 | Random Forest | -0.157 | 3.08 | -0.116 ± 0.053 |

Scenario B's negative R² means that, on this particular test split, the model performed worse than a constant prediction based on the test-set mean. Scenario A is more useful for short-term prediction, but it relies heavily on previous grades. Neither result demonstrates that the model is suitable for real educational decisions.

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The tests cover the included dataset, invalid current/previous grade rejection, reproducible splitting, pipeline training, both prediction modes, and rejection of unknown or invalid prediction inputs. GitHub Actions repeats this suite on Python 3.10, 3.11, 3.12, and 3.13.

## Project structure

```text
run.py              Application entry point and CLI options
intro.py            Animated full-screen introduction
gui.py              Tkinter desktop interface
analysis.py         Data validation, EDA, modeling, evaluation, and predictions
requirements.txt    Python dependencies
data/               Included UCI student-mat.csv dataset
outputs/            Generated charts, metrics, and conclusions (created locally)
docs/images/        Selected preview charts for the GitHub README
tests/              Automated regression tests
models/              Locally generated model bundle (not committed)
```

## Reproducibility and generated files

Running the analysis creates the charts, `outputs/model_comparison.csv`, and `outputs/conclusions.txt` locally. These generated results are intentionally not committed; only two selected preview charts are kept in `docs/images/` for the GitHub README. The analysis also creates `models/best_model.joblib` locally. The model bundle is excluded from Git because serialized scikit-learn objects can be incompatible across library versions. The bundle records its scikit-learn version; if the installed version differs, the application asks you to rerun the analysis to create a compatible local bundle.

## Limitations and responsible use

- Only 395 Mathematics records are included; the dataset is small and geographically limited.
- Observational correlations and permutation importance do not prove causation.
- The model may not generalize to different schools, countries, subjects, or future cohorts.
- Some variables are sensitive or potentially proxy sensitive circumstances. They should be treated cautiously.
- Predictions are uncertain estimates, not actual grades or judgments about a student's ability.
- The application is intended for learning, experimentation, and supportive research only.

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Tkinter · unittest

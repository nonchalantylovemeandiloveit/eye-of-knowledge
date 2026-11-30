"""
Student performance analysis and prediction (UCI Student Performance dataset).

Steps (as in the specification):
  4.1  Data loading and exploratory analysis (EDA)
  4.2  Visualization
  4.3  Data preparation (encoding, 80/20 train/test split)
  4.4  Modeling (Linear Regression, Random Forest, Gradient Boosting)
  4.5  Evaluation (MAE, RMSE, R2, 5-fold cross-validation)
  4.6  Interpretation (feature importance, top 10)
  4.7  Conclusions

This module is used by the GUI (gui.py) and can also be run from the console:
    python analysis.py [--data data/student-mat.csv] [--out outputs]
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

RANDOM_STATE = 42
MODEL_VERSION = 4
TARGET = "G3"
GRADE_COLS = ["G1", "G2"]
UCI_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

# Dark theme shared by the saved plots and the GUI
ACCENT = "#d6336c"
MUTED = "#8e9aaf"
sns.set_theme(style="darkgrid", rc={
    "figure.facecolor": "#1f1a29",
    "axes.facecolor": "#17131f",
    "axes.edgecolor": "#3a3248",
    "axes.labelcolor": "#e8e4f0",
    "axes.titlecolor": "#ffffff",
    "text.color": "#e8e4f0",
    "xtick.color": "#c9c3d6",
    "ytick.color": "#c9c3d6",
    "grid.color": "#2e2839",
    "legend.facecolor": "#1f1a29",
    "legend.edgecolor": "#3a3248",
})


def _noop(*_args, **_kwargs):
    pass


# ----------------------------------------------------------------------
# 4.1 Data loading and EDA
# ----------------------------------------------------------------------
def load_data(path=DEFAULT_DATA, log=_noop):
    """Read student-mat.csv (separator ';'). If the file is missing, try to
    download the archive from UCI and extract student-mat.csv from it."""
    path = Path(path)
    if not path.exists():
        log(f"File {path} not found, trying to download it from UCI...")
        try:
            raw = urllib.request.urlopen(UCI_URL, timeout=30).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                if "student.zip" in zf.namelist():  # sometimes a nested archive
                    with zipfile.ZipFile(io.BytesIO(zf.read("student.zip"))) as zf2:
                        data = zf2.read("student-mat.csv")
                else:
                    data = zf.read("student-mat.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            log(f"Saved to {path}")
        except Exception as exc:
            raise RuntimeError(
                f"Could not download the dataset ({exc}).\n"
                "Download it manually from "
                "https://archive.ics.uci.edu/dataset/320/student+performance,\n"
                f"unzip it and put student-mat.csv here: {path}"
            ) from exc
    try:
        df = pd.read_csv(path, sep=";")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Could not read dataset at {path}: {exc}") from exc

    required = [TARGET] + GRADE_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"This does not look like student-mat.csv (missing columns: {missing}). "
            "Make sure the separator is ';'."
        )
    if df.empty:
        raise RuntimeError("The dataset is empty.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise RuntimeError(f"Dataset contains duplicate columns: {duplicates}")
    blank_columns = [str(c) for c in df.columns if not str(c).strip()]
    if blank_columns:
        raise RuntimeError("Dataset contains empty column names.")
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[required].isna().any().any():
        raise RuntimeError("Target and grade columns must contain valid numeric values.")
    for col in required:
        if not df[col].between(0, 20).all():
            raise RuntimeError(f"Grades {col} must be between 0 and 20.")
    return df


def eda_text(df):
    """Step 4.1: size, types, missing values, statistics, G3 distribution."""
    zeros = int((df[TARGET] == 0).sum())
    lines = [
        f"Shape: {df.shape[0]} rows, {df.shape[1]} columns",
        f"Numeric columns: {df.select_dtypes(include='number').shape[1]}, "
        f"categorical columns: {df.select_dtypes(exclude='number').shape[1]}",
        f"Missing values: {int(df.isna().sum().sum())}",
        f"G3: mean {df[TARGET].mean():.2f}, median {df[TARGET].median():.1f}, "
        f"min {df[TARGET].min()}, max {df[TARGET].max()}",
        f"Students with G3 = 0: {zeros} ({zeros / len(df):.1%}) - usually students who "
        f"dropped out or did not take the final exam.",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 4.2 Visualization (all functions return Figure objects)
# ----------------------------------------------------------------------
def fig_distribution(df):
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    sns.histplot(df[TARGET], bins=21, kde=True, ax=ax, color=ACCENT)
    ax.set(title="Distribution of the final grade G3", xlabel="G3 (0-20)", ylabel="Number of students")
    fig.tight_layout()
    return fig


def fig_correlation(df):
    num = df.select_dtypes(include="number")
    fig = Figure(figsize=(11, 9))
    ax = fig.subplots()
    sns.heatmap(num.corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f",
                annot_kws={"size": 6}, ax=ax)
    ax.set_title("Correlation matrix of numeric features")
    fig.tight_layout()
    return fig


def fig_relationships(df):
    fig = Figure(figsize=(15, 8))
    axes = fig.subplots(2, 3)
    sns.scatterplot(data=df, x="G2", y=TARGET, alpha=0.5, ax=axes[0, 0], color=ACCENT)
    axes[0, 0].set_title("G3 vs. G2")
    sns.scatterplot(data=df, x="G1", y=TARGET, alpha=0.5, ax=axes[0, 1], color=ACCENT)
    axes[0, 1].set_title("G3 vs. G1")
    sns.boxplot(data=df, x="studytime", y=TARGET, ax=axes[0, 2], color="#f1a7c0")
    axes[0, 2].set_title("G3 vs. weekly study time (1-4)")
    sns.boxplot(data=df, x="failures", y=TARGET, ax=axes[1, 0], color="#f1a7c0")
    axes[1, 0].set_title("G3 vs. past class failures")
    sns.scatterplot(data=df, x="absences", y=TARGET, alpha=0.5, ax=axes[1, 1], color=ACCENT)
    axes[1, 1].set_title("G3 vs. absences")
    sns.boxplot(data=df, x="higher", y=TARGET, ax=axes[1, 2], color="#f1a7c0")
    axes[1, 2].set_title("G3 vs. wants higher education")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# 4.3 Data preparation
# ----------------------------------------------------------------------
def prepare(df, drop_grades=False):
    """Split raw columns before preprocessing to avoid train/test leakage."""
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=[TARGET] + (GRADE_COLS if drop_grades else []))
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------
# 4.4-4.5 Modeling and evaluation
# ----------------------------------------------------------------------
def build_preprocessor(X):
    """Build preprocessing that is fitted only inside each CV training fold."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop")


def build_models(X):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    estimators = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=2,
            loss="huber", random_state=RANDOM_STATE
        ),
    }
    return {
        name: Pipeline([
            ("preprocess", build_preprocessor(X)),
            ("model", estimator),
        ])
        for name, estimator in estimators.items()
    }


def clipped_r2(y_true, y_pred):
    """R² for predictions constrained to the valid grade range [0, 20]."""
    from sklearn.metrics import r2_score
    return r2_score(y_true, np.clip(y_pred, 0, 20))


def evaluate_scenario(df, drop_grades, label):
    """Select models by train-only CV; evaluate the holdout test set once."""
    from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error
    from sklearn.model_selection import KFold, cross_val_score

    X_tr, X_te, y_tr, y_te = prepare(df, drop_grades)
    folds = min(5, len(y_tr))
    if folds < 2:
        raise ValueError("At least 3 rows are required for train/test evaluation.")
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(clipped_r2)
    rows, fitted = [], {}
    for name, model in build_models(X_tr).items():
        # Preprocessing is inside the pipeline, so each CV fold learns its own encoders/imputers.
        cv = cross_val_score(model, X_tr, y_tr, cv=kf, scoring=scorer, n_jobs=1)
        model.fit(X_tr, y_tr)
        pred = np.clip(model.predict(X_te), 0, 20)
        rows.append({
            "Scenario": label,
            "Model": name,
            "MAE": mean_absolute_error(y_te, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
            "R2 (test)": clipped_r2(y_te, pred),
            "R2 (CV mean)": cv.mean(),
            "R2 (CV std)": cv.std(),
        })
        fitted[name] = (model, pred)
    return pd.DataFrame(rows), fitted, X_te, y_te


def fig_model_comparison(results):
    fig = Figure(figsize=(9, 5))
    ax = fig.subplots()
    sns.barplot(data=results, x="Model", y="R2 (test)", hue="Scenario",
                palette=[ACCENT, MUTED], ax=ax)
    ax.axhline(0.7, color="white", ls="--", lw=1, label="R2 = 0.7 threshold")
    ax.set(title="Model comparison: R2 on the test set", ylabel="R2 (test)")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_pred_vs_actual(y_true, y_pred, model_name):
    fig = Figure(figsize=(6.5, 6))
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, alpha=0.65, color=ACCENT)
    ax.plot([0, 20], [0, 20], "--", lw=1, color="white")
    ax.set(title=f"{model_name}: predicted vs. actual (scenario A)",
           xlabel="Actual G3", ylabel="Predicted G3", xlim=(0, 20), ylim=(0, 20))
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# 4.6 Feature importance
# ----------------------------------------------------------------------
def top_importances(model, X_test, y_test, n=10):
    """Permutation importance on held-out raw features (not impurity importance)."""
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import make_scorer

    result = permutation_importance(
        model, X_test, y_test, scoring=make_scorer(clipped_r2), n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=1,
    )
    importance = pd.Series(result.importances_mean, index=X_test.columns)
    return importance.sort_values(ascending=False).head(n)


def fig_importance(imp, title):
    fig = Figure(figsize=(8, 5.5))
    ax = fig.subplots()
    sns.barplot(x=imp.values, y=imp.index, color=ACCENT, ax=ax)
    ax.set(title=title, xlabel="Feature importance", ylabel="")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# 4.7 Conclusions
# ----------------------------------------------------------------------
def conclusions_text(results, best_a, best_b, imp_a, imp_b, corr):
    ra = results[results["Scenario"].str.startswith("A") & (results["Model"] == best_a)].iloc[0]
    rb = results[results["Scenario"].str.startswith("B") & (results["Model"] == best_b)].iloc[0]
    status = "MET" if ra["R2 (test)"] >= 0.7 else "NOT MET"
    return f"""CONCLUSIONS

1. Model quality
   Scenario A (with G1 and G2): best model is {best_a}.
   Test R2 = {ra['R2 (test)']:.3f}, MAE = {ra['MAE']:.2f}, RMSE = {ra['RMSE']:.2f} points (grades are 0-20).
   Training-only CV R2 = {ra['R2 (CV mean)']:.3f} +/- {ra['R2 (CV std)']:.3f}.
   Readiness criterion (test R2 >= 0.7): {status}.

2. Which factors matter most
   Scenario A: top 3 are {', '.join(imp_a.index[:3])}. Grades from earlier periods (especially G2)
   explain most of the variance of G3: performance is very persistent.
   Strongest linear correlation with G3: {corr.index[0]} ({corr.iloc[0]:.2f}).

3. What remains without earlier grades
   Scenario B (without G1 and G2): best model is {best_b}, R2 = {rb['R2 (test)']:.3f}, MAE = {rb['MAE']:.2f}.
   Main factors: {', '.join(imp_b.index[:5])}.
   Accuracy is lower, so background factors (study time, past failures, absences,
   parents' education, alcohol, free time) predict the grade worse than the grade history does.

4. Limitations
   - The dataset is small (about 400 records) and covers two schools in one country (Portugal).
   - Students with G3 = 0 (dropped out / did not take the exam) are hard to predict for any model.
   - G1 and G2 almost duplicate the target: model A is good for short-term forecasts
     but does not explain the causes of success; use scenario B for that.
   - Feature importance shows association, not causation.
   - The model may not transfer to other countries, schools or years.

5. Ethics
   The model is meant only for analysis and for supporting students (for example, to notice
   earlier who needs help), not for decisions about students (expulsion, grading, selection).
"""


# ----------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------
def run_analysis(df, log=_noop):
    """Run steps 4.2-4.7. Returns a dict with figures, tables, models and text."""
    log("Step 4.1: exploratory analysis")
    eda = eda_text(df)
    log(eda)

    log("\nStep 4.2: building plots")
    num = df.select_dtypes(include="number")
    corr = num.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
    figures = {
        "1. G3 distribution": fig_distribution(df),
        "2. Correlation matrix": fig_correlation(df),
        "3. Key relationships": fig_relationships(df),
    }
    log("Top correlations with G3:\n" + corr.head(6).round(3).to_string())

    log("\nSteps 4.3-4.5: 80/20 split, train-only cross-validation, training, holdout metrics")
    log("Scenario A uses all features; scenario B drops G1 and G2.")
    res_a, fit_a, X_a, yte_a = evaluate_scenario(df, False, "A: with G1, G2")
    log("Scenario A done")
    res_b, fit_b, X_b, yte_b = evaluate_scenario(df, True, "B: without G1, G2")
    log("Scenario B done")
    results = pd.concat([res_a, res_b], ignore_index=True)

    best_a = res_a.sort_values("R2 (CV mean)", ascending=False).iloc[0]["Model"]
    best_b = res_b.sort_values("R2 (CV mean)", ascending=False).iloc[0]["Model"]
    figures["4. Model comparison"] = fig_model_comparison(results)
    figures["5. Predicted vs. actual"] = fig_pred_vs_actual(yte_a, fit_a[best_a][1], best_a)

    log("\nStep 4.6: feature importance")
    trees = ["Random Forest", "Gradient Boosting"]

    def best_tree(res):
        return res[res["Model"].isin(trees)].sort_values(
            "R2 (CV mean)", ascending=False).iloc[0]["Model"]

    tree_a, tree_b = best_tree(res_a), best_tree(res_b)
    imp_a = top_importances(fit_a[tree_a][0], X_a, yte_a)
    imp_b = top_importances(fit_b[tree_b][0], X_b, yte_b)
    figures["6. Top 10 factors (A)"] = fig_importance(imp_a, f"Top 10 factors ({tree_a}, scenario A)")
    figures["7. Top 10 factors (B)"] = fig_importance(
        imp_b, f"Top 10 factors ({tree_b}, scenario B: without G1/G2)")

    raw = df.drop(columns=[TARGET])
    defaults = {c: (raw[c].median() if pd.api.types.is_numeric_dtype(raw[c]) else raw[c].mode()[0])
                for c in raw.columns}
    from sklearn import __version__ as sklearn_version
    numeric_columns = raw.select_dtypes(include="number").columns.tolist()
    bundle = {
        "version": MODEL_VERSION,
        "sklearn_version": sklearn_version,
        "numeric_columns": numeric_columns,
        "with_grades": {"model": fit_a[best_a][0], "name": best_a,
                        "r2": float(res_a[res_a["Model"] == best_a]["R2 (test)"].iloc[0]),
                        "mae": float(res_a[res_a["Model"] == best_a]["MAE"].iloc[0])},
        "without_grades": {"model": fit_b[best_b][0], "name": best_b,
                           "r2": float(res_b[res_b["Model"] == best_b]["R2 (test)"].iloc[0]),
                           "mae": float(res_b[res_b["Model"] == best_b]["MAE"].iloc[0])},
        "defaults": defaults,
        "raw_columns": list(raw.columns),
    }
    text = conclusions_text(results, best_a, best_b, imp_a, imp_b, corr)
    log("\n" + text)
    ra = results[results["Scenario"].str.startswith("A") & (results["Model"] == best_a)].iloc[0]
    return {
        "eda": eda, "results": results, "figures": figures, "bundle": bundle,
        "conclusions": text, "r2_best": float(ra["R2 (test)"]), "criterion_met": bool(ra["R2 (test)"] >= 0.7),
    }


def save_outputs(res, out_dir=BASE_DIR / "outputs"):
    """Save plots, the comparison table, the conclusions and the model to disk."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in res["figures"].items():
        fname = name.lower().replace(". ", "_").replace(" ", "_").replace("(", "").replace(")", "")
        fig.savefig(out / f"{fname}.png", dpi=150)
    res["results"].to_csv(out / "model_comparison.csv", index=False)
    (out / "conclusions.txt").write_text(res["conclusions"], encoding="utf-8")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(res["bundle"], MODEL_PATH)
    return out


def load_bundle():
    """Load a compatible local model bundle, or None if it needs rebuilding."""
    if MODEL_PATH.exists():
        try:
            from sklearn import __version__ as sklearn_version
            bundle = joblib.load(MODEL_PATH)
            compatible = (
                bundle.get("version") == MODEL_VERSION
                and bundle.get("sklearn_version") == sklearn_version
            )
            return bundle if compatible else None
        except Exception:
            return None
    return None


def predict_grade(bundle, values, use_grades=True):
    """Predict G3 from raw feature values, filling omitted fields with training defaults.

    Unknown feature names and invalid numeric inputs are rejected instead of being
    silently ignored or passed into a fitted preprocessing pipeline.
    """
    if not isinstance(values, dict):
        raise TypeError("Prediction values must be supplied as a dictionary.")
    allowed = set(bundle["raw_columns"])
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"Unknown prediction feature(s): {', '.join(unknown)}")

    numeric_columns = set(bundle.get("numeric_columns", []))
    for key, value in values.items():
        if key in numeric_columns and value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{key}' must be numeric.") from exc
            if not np.isfinite(number):
                raise ValueError(f"Feature '{key}' must be a finite number.")

    part = bundle["with_grades" if use_grades else "without_grades"]
    data = dict(bundle["defaults"])
    data.update(values)
    cols = [c for c in bundle["raw_columns"] if use_grades or c not in GRADE_COLS]
    row_values = {c: data[c] for c in cols}
    for key in numeric_columns.intersection(cols):
        if row_values[key] is not None:
            row_values[key] = float(row_values[key])
    row = pd.DataFrame([row_values], columns=cols)
    # The fitted pipeline performs imputation and category encoding consistently.
    return float(np.clip(part["model"].predict(row)[0], 0, 20))


def main(data_path=DEFAULT_DATA, out_dir=BASE_DIR / "outputs"):
    df = load_data(data_path, log=print)
    res = run_analysis(df, log=print)
    out = save_outputs(res, out_dir)
    print(f"\nAll results saved to: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(BASE_DIR / "outputs"))
    args = ap.parse_args()
    try:
        main(args.data, args.out)
    except RuntimeError as exc:
        raise SystemExit(str(exc))

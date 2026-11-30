# Eye of Knowledge — Demo Video Script

**Recommended length:** 2–3 minutes  
**Format:** screen recording with your voice; 1080p if available  
**Language:** English (or record in Russian and add English subtitles)

## Before recording
1. Open the project in PyCharm.
2. Activate the virtual environment and run `python run.py`.
3. Keep the included dataset available. Do not show personal files or private browser tabs.
4. Close notifications and set the display to a readable resolution.
5. Record the workflow below. Speak naturally; use the text as a guide, not something to memorize.

## Recording plan

### 0:00–0:15 — Introduction
**On screen:** show the application introduction and main window.

**Say:**  
“Hello! This is Eye of Knowledge, a Python desktop application for exploring student performance data and experimenting with machine-learning models. I developed it as an educational research project. It is designed for analysis and learning, not for automated decisions about students.”

### 0:15–0:35 — Load the dataset
**On screen:** open the Data tab, click **Load dataset**, and show the data preview.

**Say:**  
“The application uses the UCI Student Performance Mathematics dataset. It contains 395 records and 33 columns from two schools in Portugal. I can load the data and inspect its structure before running the analysis.”

### 0:35–1:05 — Run analysis
**On screen:** open Analysis and click **Run analysis**. Show the model comparison table.

**Say:**  
“The analysis validates the data, explores patterns, and compares Linear Regression, Random Forest and Gradient Boosting. I evaluate two scenarios: one includes earlier grades, G1 and G2; the other excludes them. The data is split into training and test sets. Five-fold cross-validation on the training data is used for model selection, and the held-out test set is used for final evaluation.”

### 1:05–1:35 — Charts
**On screen:** open Charts. Briefly show the grade distribution, correlation matrix, model comparison and feature-importance charts.

**Say:**  
“These charts help explain the dataset and the model results. Earlier grades are strongly related to the final grade. Without earlier grades, the other variables provide much weaker predictive information. Feature importance describes how the fitted model uses variables; it does not prove that those variables cause a particular result.”

### 1:35–1:55 — Prediction interface
**On screen:** open Predict. Demonstrate the blank input form. If you enter example values, make clear they are fictional.

**Say:**  
“The prediction tab lets a user experiment with a student profile. The estimate is only an approximation and should not be treated as an actual grade or a judgment about a student.”

### 1:55–2:25 — Results and limitations
**On screen:** show the model comparison table, then open Summary.

**Say:**  
“Model selection is based on the mean cross-validation R-squared on the training data, which selects Random Forest in both scenarios. The held-out test results are not identical to that selection: in Scenario A, Linear Regression has the highest test R-squared at 0.602, compared with 0.577 for Random Forest and 0.595 for Gradient Boosting. In Scenario B, Gradient Boosting has the least negative test R-squared at minus 0.150, while Random Forest scores minus 0.157. All Scenario B test R-squared values are negative, meaning these models perform worse than predicting the test-set mean on this split. The dataset is small and limited to two schools, so the results cannot be assumed to generalize.”

### 2:25–2:40 — Closing
**On screen:** return to the main window or show the GitHub repository.

**Say:**  
“This project demonstrates my work with Python, data analysis, visualization, machine-learning pipelines, model evaluation and software testing. Thank you for watching.”

## Recording tips
- Move the mouse slowly and pause briefly on each important screen.
- Do not claim that the model is highly accurate or ready for real-world educational decisions.
- Avoid showing real student identities; keep the demo focused on aggregate results and the application interface.
- If the analysis takes time, record that section separately and edit out long waits.
- Save the final video as `docs/demo-video.mp4` if you later decide to commit it. Alternatively, add an unlisted video link to the README.

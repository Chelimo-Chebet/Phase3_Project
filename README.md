# Diabetes Risk Classification

A machine learning project that classifies patients into one of three diabetes risk categories — **Healthy**, **Pre-Diabetic**, or **Diabetic** — using CDC survey and health indicator data, enabling earlier clinical intervention and more efficient resource allocation.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Models](#models)
- [Results](#results)
- [Key Findings](#key-findings)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Requirements](#requirements)
- [Usage](#usage)

---

## Overview

**Stakeholder:** Community Health Clinic / Public Health Department

**Problem:** Diabetes affects hundreds of millions of people globally, yet many cases go undiagnosed until complications arise. This project builds a classifier that uses basic health survey data — no expensive lab work required — so clinicians can flag high-risk patients during routine check-ins.

**Success Metric:** Macro-averaged F1 Score, chosen because:
- Classes are imbalanced (pre-diabetic patients are underrepresented)
- Macro-F1 gives equal weight to each class, penalising models that ignore minorities
- False negatives (missing a diabetic patient) are clinically costly

---

## Dataset

**Source:** [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891) — UCI ML Repository (ID: 891)

Fetched directly via the `ucimlrepo` Python package; no manual download needed.

**Target variable (3 classes):**

| Label | Description |
|-------|-------------|
| 0 | Healthy (No Diabetes) |
| 1 | Pre-Diabetic |
| 2 | Diabetic |

**Key features include:** BMI, Age, Blood Pressure, Glucose-related indicators, Mental and Physical Health scores, and other CDC survey responses.

---

## Project Structure

```
diabetes_classification_project.ipynb   # Main notebook (all code, EDA, modelling, evaluation)
README.md
```

---

## Methodology

The project follows the CRISP-DM framework across six phases:

1. **Business Understanding** — Define the clinical problem, stakeholder needs, and success criteria.
2. **Data Understanding** — Exploratory data analysis: class distribution, feature distributions, correlation analysis.
3. **Data Preparation** — Train/test split (80/20, stratified), StandardScaler applied to Logistic Regression inputs only.
4. **Modelling** — Iterative model development from simple baseline to ensemble (see below).
5. **Evaluation** — Macro F1 compared across models; confusion matrices and classification reports for each.
6. **Conclusions & Recommendations** — Business implications, limitations, and next steps.

---

## Models

Five models were trained and compared:

| # | Model | Notes |
|---|-------|-------|
| 1 | **Baseline Logistic Regression** | Default hyperparameters; scaled features |
| 2 | **Tuned Logistic Regression** | `class_weight='balanced'`; `C` tuned via 5-fold GridSearchCV |
| 3 | **Baseline Decision Tree** | Unpruned; unscaled features |
| 4 | **Tuned Decision Tree** | `max_depth`, `min_samples_leaf`, and `class_weight` tuned via GridSearchCV |
| 5 | **Random Forest** | 100 trees, `class_weight='balanced'`; best overall performance |

A shared `evaluate_model()` helper handles fitting, reporting, and confusion matrix display consistently across all models.

---

## Results

**Best model: Random Forest** (100 trees, balanced class weights)

The Random Forest outperformed all other models by capturing non-linear feature interactions while mitigating overfitting through ensemble averaging. The tuned Logistic Regression offered the best interpretability-to-performance trade-off among linear models.

A full comparison table (Train Macro F1, Test Macro F1, Overfit Gap) is generated automatically at the end of Section 5 in the notebook.

---

## Key Findings

- **Top predictive features:** Glucose levels, BMI, and Age were the strongest predictors of diabetes classification.
- **Class imbalance:** Pre-diabetic patients are underrepresented; `class_weight='balanced'` consistently improved recall for this group.
- **Tree overfitting:** The unpruned Decision Tree showed a large train/test gap; pruning via GridSearchCV reduced this significantly.
- **Ensemble advantage:** Random Forest reduced variance compared to a single tree while maintaining strong recall on the diabetic class.

---

## Limitations

- **Class imbalance** — fewer pre-diabetic observations may reduce classification reliability for that group.
- **Population coverage** — the CDC dataset may not represent all demographic groups equally.
- **Missing variables** — diet, physical activity, family history, and medication usage are not included, limiting real-world generalisability.

---

## Future Work

- Explore gradient boosting methods (XGBoost, LightGBM) for additional performance gains
- Engineer new features (e.g., interaction terms between BMI and Age)
- Build a `sklearn` Pipeline to streamline preprocessing and modelling
- Collect larger, more balanced datasets across diverse populations
- Deploy the final model as an interactive clinical risk-assessment tool

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
ucimlrepo
```

Install all dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo
```

---

## Usage

1. Clone or download the repository.
2. Install the requirements above.
3. Open and run `diabetes_classification_project.ipynb` top-to-bottom in Jupyter Notebook or JupyterLab.
   - The dataset is fetched automatically from UCI; no manual download is required.
4. Fill in the observation cells (marked with `> Write observations here`) after each model to complete the analysis narrative.

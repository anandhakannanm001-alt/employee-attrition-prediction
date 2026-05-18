# Employee Attrition Prediction

A machine learning project that predicts whether an employee will **leave the company** (attrition) using **Logistic Regression**. The dataset is downloaded from **Kaggle** (IBM HR Analytics Employee Attrition), and the model is deployed through a **Streamlit** web application.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Download Dataset from Kaggle](#download-dataset-from-kaggle)
4. [Dataset](#dataset)
5. [Project Structure](#project-structure)
6. [How It Works](#how-it-works)
7. [Installation](#installation)
8. [Usage Guide](#usage-guide)
9. [Streamlit Web App](#streamlit-web-app)
10. [Model Details](#model-details)
11. [Evaluation Metrics](#evaluation-metrics)
12. [Screenshots](#screenshots)
13. [Troubleshooting](#troubleshooting)

---

## Project Overview

Employee attrition (employees leaving the organization) is costly for companies. HR teams need early signals about which employees are at risk of leaving so they can take retention actions (salary review, role change, work-life balance support, etc.).

This project:

- Loads and preprocesses HR employee data from `data/employee_data.csv`
- Trains a **Logistic Regression** classifier
- Saves the trained pipeline to `models/model.pkl`
- Provides a **Streamlit app** (`app.py`) for interactive predictions
- Includes a Jupyter notebook (`notebooks/analysis.ipynb`) for exploratory data analysis

---

## Problem Statement

**Input:** Employee profile (age, department, job role, salary, satisfaction scores, overtime, etc.)

**Output:**  
- Whether the employee is likely to leave (`Yes` / `No`)  
- Probability of attrition (0% to 100%)  
- Risk level (`High` or `Low`)

**Target variable:** `Attrition`  
- `Yes` = employee left the company  
- `No` = employee stayed  

This is a **binary classification** problem solved with logistic regression.

---

## Download Dataset from Kaggle

This project uses the **IBM HR Analytics Employee Attrition & Performance** dataset from Kaggle.  
You need to download it yourself and place it in the `data/` folder before training or running the app.

### Kaggle dataset link

**[IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)**

- **Publisher:** pavansubhasht  
- **Dataset name:** IBM HR Analytics Attrition Dataset  
- **Original file name:** `WA_Fn-UseC_-HR-Employee-Attrition.csv`  
- **License:** See Kaggle dataset page (Open Database License / community terms)

### Step-by-step download

1. Create a free account at [https://www.kaggle.com](https://www.kaggle.com) (if you do not have one).
2. Open the dataset page:  
   [https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
3. Click **Download** (you may need to accept the dataset rules on first download).
4. Extract the ZIP file on your computer.
5. Find the CSV file: `WA_Fn-UseC_-HR-Employee-Attrition.csv`
6. Copy or rename it to **`employee_data.csv`**
7. Move it into this project folder:

```
employee-attrition-prediction/data/employee_data.csv
```

### Folder after download

```
employee-attrition-prediction/
└── data/
    └── employee_data.csv    ← your downloaded file (renamed)
```

> **Important:** The code reads only `data/employee_data.csv`. If the file has a different name or location, training and the Streamlit app will fail.

### Alternative: Kaggle API (optional)

If you use the [Kaggle API](https://www.kaggle.com/docs/api):

```bash
pip install kaggle
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset
```

Then unzip and rename the CSV to `data/employee_data.csv` as described above.

---

## Dataset

| Property | Value |
|----------|-------|
| File (in this project) | `data/employee_data.csv` |
| Source | [Kaggle — IBM HR Analytics Employee Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) |
| Original Kaggle file | `WA_Fn-UseC_-HR-Employee-Attrition.csv` |
| Records | 1,470 employees |
| Features | 35 columns |
| Attrition rate | ~16% Yes, ~84% No (imbalanced classes) |

### Columns removed before training

These columns are dropped because they are identifiers or constant for all rows:

| Column | Reason |
|--------|--------|
| `EmployeeNumber` | Unique ID (not predictive) |
| `EmployeeCount` | Always 1 |
| `Over18` | Always Yes |
| `StandardHours` | Always 80 |

### Features used by the model

**Numeric (22):**  
`Age`, `DailyRate`, `DistanceFromHome`, `Education`, `EnvironmentSatisfaction`, `HourlyRate`, `JobInvolvement`, `JobLevel`, `JobSatisfaction`, `MonthlyIncome`, `MonthlyRate`, `NumCompaniesWorked`, `PercentSalaryHike`, `PerformanceRating`, `RelationshipSatisfaction`, `StockOptionLevel`, `TotalWorkingYears`, `TrainingTimesLastYear`, `WorkLifeBalance`, `YearsAtCompany`, `YearsInCurrentRole`, `YearsSinceLastPromotion`, `YearsWithCurrManager`

**Categorical (7):**  
`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`

---

## Project Structure

```
employee-attrition-prediction/
│
├── data/
│   └── employee_data.csv      # HR dataset (all employee records)
│
├── notebooks/
│   └── analysis.ipynb       # EDA, charts, and model evaluation
│
├── src/
│   ├── preprocessing.py     # Load data, encode features, train/test split
│   ├── train_model.py       # Train logistic regression and save model.pkl
│   └── predict.py           # Load model and run predictions
│
├── models/
│   └── model.pkl            # Saved trained pipeline (created after training)
│
├── app.py                   # Streamlit web application
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation (this file)
└── screenshots/             # Store UI screenshots for reports
```

### File descriptions

| File | Purpose |
|------|---------|
| `preprocessing.py` | Reads CSV, scales numeric columns, one-hot encodes categories, splits data 80/20 |
| `train_model.py` | Fits logistic regression, prints accuracy/F1/ROC-AUC, saves `model.pkl` |
| `predict.py` | Functions `predict_attrition()` and `predict_batch()` for inference |
| `app.py` | Interactive UI: pick sample employee or enter fields, get prediction |
| `analysis.ipynb` | Visual exploration: attrition counts, income vs attrition, correlations, confusion matrix |

---

## How It Works

### Step 1 — Preprocessing (`preprocessing.py`)

1. Load `employee_data.csv` with pandas  
2. Drop ID and constant columns  
3. Separate features (`X`) and target (`y`)  
   - Target: `Attrition == "Yes"` → `1`, else `0`  
4. Build a scikit-learn `ColumnTransformer`:  
   - **StandardScaler** on numeric features  
   - **OneHotEncoder** on categorical features  
5. Split data: 80% train, 20% test (stratified by attrition)

### Step 2 — Training (`train_model.py`)

1. Create `LogisticRegression` with `class_weight='balanced'` (handles imbalanced data)  
2. Combine preprocessing + model in a single `Pipeline`  
3. Train on training set  
4. Evaluate on test set  
5. Save entire pipeline to `models/model.pkl` using joblib  

### Step 3 — Prediction (`predict.py`)

1. Load `model.pkl`  
2. Pass employee features as a dictionary or DataFrame row  
3. Return attrition probability and risk label  

### Step 4 — Web app (`app.py`)

1. Load model and dataset  
2. User selects a sample employee or edits fields in the sidebar  
3. Click **Predict employee attrition**  
4. Display probability, risk level, and comparison with actual attrition (for samples)  

---

## Installation

### Prerequisites

- Python 3.10 or higher  
- pip  
- **Dataset downloaded from Kaggle** and saved as `data/employee_data.csv` (see [Download Dataset from Kaggle](#download-dataset-from-kaggle))

### Steps

1. **Download the dataset from Kaggle** and place it at `data/employee_data.csv`.

2. Open terminal and go to the project folder:

```bash
cd employee-attrition-prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

### Dependencies

| Package | Used for |
|---------|----------|
| pandas, numpy | Data handling |
| scikit-learn | Logistic regression, preprocessing, metrics |
| joblib | Save/load `model.pkl` |
| streamlit | Web application |
| matplotlib, seaborn | Charts in notebook |
| jupyter, ipykernel | Run `analysis.ipynb` |

---

## Usage Guide

### 1. Train the model

Run this **before** using the app or predict script (creates `models/model.pkl`):

```bash
python src/train_model.py
```

**Example output:**

```
Model saved to: .../models/model.pkl
Accuracy: 0.7517
F1 Score: 0.4511
ROC-AUC:  0.8032
```

### 2. Predict from Python

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))

from predict import predict_attrition

employee = {
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 1000,
    "Department": "Sales",
    "DistanceFromHome": 5,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 3,
    "Gender": "Male",
    "HourlyRate": 80,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Sales Executive",
    "JobSatisfaction": 3,
    "MaritalStatus": "Single",
    "MonthlyIncome": 5000,
    "MonthlyRate": 15000,
    "NumCompaniesWorked": 2,
    "OverTime": "Yes",
    "PercentSalaryHike": 15,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 2,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 2,
    "YearsAtCompany": 3,
    "YearsInCurrentRole": 2,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 2,
}

result = predict_attrition(employee)
print(result)
```

**Example result:**

```python
{
    "will_leave": True,
    "attrition_probability": 0.7521,
    "retention_probability": 0.2479,
    "risk_level": "High"
}
```

### 3. Run exploratory analysis

```bash
jupyter notebook notebooks/analysis.ipynb
```

The notebook covers:

- Dataset shape and attrition distribution  
- Visual comparisons (income, overtime vs attrition)  
- Feature correlations  
- Model training and confusion matrix  

---

## Streamlit Web App

### Start the app

```bash
python -m streamlit run app.py
```

Open the URL shown in the terminal (usually **http://localhost:8501**).

> **Windows tip:** If `streamlit` is not recognized, always use `python -m streamlit run app.py`.

### Using the app

1. **Sidebar — Employee profile**  
   - Toggle **Use employee from dataset** to load a real row from `employee_data.csv`  
   - Or turn it off and set values manually  
   - Sections: Demographics, Job details, Compensation & satisfaction, Other HR fields  

2. **Attrition prediction tab**  
   - Click **Predict employee attrition**  
   - View: Will leave?, probability, risk level, progress bar  

3. **Employee dataset tab**  
   - Preview first 20 rows of the CSV  
   - Bar chart of attrition counts  

4. **Model info tab**  
   - Project summary and retrain instructions  

---

## Model Details

| Setting | Value |
|---------|-------|
| Algorithm | Logistic Regression |
| Regularization | C = 1.0 |
| Class weight | balanced (helps minority class "Yes") |
| Max iterations | 1000 |
| Train/test split | 80% / 20%, stratified |
| Random seed | 42 |
| Preprocessing | StandardScaler + OneHotEncoder |
| Saved artifact | Full pipeline in `models/model.pkl` |

### Why Logistic Regression?

- Simple and interpretable for academic/beginner ML projects  
- Works well with mixed numeric and categorical HR features after encoding  
- Outputs probabilities (useful for risk scoring)  
- Fast to train on 1,470 rows  

### Why `class_weight='balanced'`?

Most employees did **not** leave (~84% No). Without balancing, the model could predict "No" for everyone and still get high accuracy. Balanced weights give more importance to the smaller "Yes" class.

---

## Evaluation Metrics

After training, these metrics are printed on the **test set** (20% held-out data):

| Metric | Meaning | Typical value |
|--------|---------|----------------|
| **Accuracy** | % of correct predictions | ~75% |
| **F1 Score** | Balance of precision and recall for attrition class | ~0.45 |
| **ROC-AUC** | How well the model ranks leavers vs stayers | ~0.80 |

> **Note:** Accuracy alone is misleading on imbalanced data. F1 and ROC-AUC are more meaningful for attrition detection.

**Risk threshold:** Probability ≥ 0.5 → predicted to leave (`High` risk).

---

## Screenshots

Save images of your Streamlit app in the `screenshots/` folder, for example:

- Home / prediction screen  
- Sample employee selected  
- High vs low attrition risk results  
- Dataset preview tab  

Example filenames:

```
screenshots/prediction_result.png
screenshots/sidebar_inputs.png
screenshots/dataset_tab.png
```

---

## Troubleshooting

### `FileNotFoundError` or missing `employee_data.csv`

Download the dataset from Kaggle and save it as:

```
data/employee_data.csv
```

See [Download Dataset from Kaggle](#download-dataset-from-kaggle).

### `Model not found` error

Train the model first:

```bash
python src/train_model.py
```

### `streamlit` command not found (Windows)

Use:

```bash
python -m streamlit run app.py
```

### Wrong app opens (House Price Predictor)

Another Streamlit project on your PC may be using port 8501. Either:

- Stop other Streamlit terminals (`Ctrl+C`), or  
- Run on a different port:

```bash
python -m streamlit run app.py --server.port 8502
```

Then open **http://localhost:8502**.

### Error when changing sample employee

Restart the app after updating `app.py`. Use a hard refresh in the browser (`Ctrl+Shift+R`).

### Missing feature in prediction

Ensure all numeric and categorical fields from the [features list](#features-used-by-the-model) are provided. The Streamlit app includes every required field.

---

## Workflow Summary

```
Kaggle dataset (download)
        ↓
data/employee_data.csv
        ↓
  preprocessing.py  →  train/test split, encoding, scaling
        ↓
   train_model.py   →  logistic regression → model.pkl
        ↓
    predict.py / app.py  →  attrition probability & risk
```

---

## Author Notes

This project is designed for learning **logistic regression** with real HR data: data loading, preprocessing, training, evaluation, and deployment with Streamlit. For production use, you would add cross-validation, hyperparameter tuning, and model monitoring.

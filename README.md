# GPA Prediction Using Linear Regression

This project demonstrates a simple and interpretable Linear Regression model to predict student GPA based on:
- study hours
- attendance percentage
- extracurricular activity count

## Features implemented

- Data loading from CSV
- Data cleaning (duplicates, nulls, range validation)
- Feature engineering (normalization, engagement score, interaction terms)
- Train-test split
- Linear Regression training
- Evaluation with MSE, RMSE, R^2
- Residual plots and actual-vs-predicted plots
- Coefficient-based feature impact analysis
- Example prediction with derived features

## Run

1. Create virtual environment (recommended):
   - `python -m venv venv`
   - `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (macOS/Linux)
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Run script:
   - `python gpa_linear_regression.py`

## Output

- `residual_plot.png`
- `actual_vs_predicted.png`

## Dataset

- `data/gpa_data.csv` (sample training data)

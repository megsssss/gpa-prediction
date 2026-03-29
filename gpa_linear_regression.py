import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load data
file_path = 'data/gpa_data.csv'
df = pd.read_csv(file_path)

# 2. Data cleaning
# we use simple checks; in a production dataset we would handle missing values, outliers, type conversion
print('Initial data shape:', df.shape)
print(df.describe())

# Ensure no duplicates, no missing values
df = df.drop_duplicates()
df = df.dropna()

# 3. Feature engineering
# Convert attendance to 0-1
df['attendance_norm'] = df['attendance_pct'] / 100.0

# Create engagement score: combination of attendance and extracurricular activities
df['engagement_score'] = df['attendance_norm'] * (1 + df['extracurricular_count'] * 0.1)

# Normalize study hours
df['study_hours_norm'] = (df['study_hours'] - df['study_hours'].min()) / (df['study_hours'].max() - df['study_hours'].min())

# Interaction term: study hours * attendance
df['study_attendance_interaction'] = df['study_hours_norm'] * df['attendance_norm']

# Data quality: remove impossible rows
mask = (df['study_hours'] >= 0) & (df['attendance_pct'] >= 0) & (df['attendance_pct'] <= 100)
df = df[mask]

# 4. Prepare features and target
features = ['study_hours', 'attendance_pct', 'extracurricular_count', 'engagement_score', 'study_attendance_interaction']
X = df[features]
y = df['GPA']

# 5. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# 6. Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 7. Predictions + evaluation
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print('\nModel coefficients:')
for feature, coef in zip(features, model.coef_):
    print(f'- {feature}: {coef:.4f}')
print(f'Intercept: {model.intercept_:.4f}')
print(f'MSE: {mse:.4f}')
print(f'RMSE: {rmse:.4f}')
print(f'R^2: {r2:.4f}')

# 8. Residual analysis
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('Predicted GPA')
plt.ylabel('Residual (Actual - Predicted)')
plt.title('Residual Plot')
plt.tight_layout()
plt.savefig('residual_plot.png')
plt.close()

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color='navy')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('Actual GPA')
plt.ylabel('Predicted GPA')
plt.title('Actual vs Predicted GPA')
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
plt.close()

print('\nSaved residual and actual-vs-predicted plots: residual_plot.png, actual_vs_predicted.png')

# 9. Interpretability
print('\nFeature impact:')
importance_df = pd.DataFrame({'feature': features, 'coefficient': model.coef_})
importance_df['abs_coefficient'] = importance_df['coefficient'].abs()
importance_df = importance_df.sort_values('abs_coefficient', ascending=False)
print(importance_df[['feature', 'coefficient']])

# 10. Example prediction
# Create example with all features
example_study_hours = 9
example_attendance = 88
example_extracurricular = 2

# Compute derived features
attendance_norm = example_attendance / 100.0
engagement_score = attendance_norm * (1 + example_extracurricular * 0.1)
study_hours_norm = (example_study_hours - df['study_hours'].min()) / (df['study_hours'].max() - df['study_hours'].min())
study_attendance_interaction = study_hours_norm * attendance_norm

example = np.array([[example_study_hours, example_attendance, example_extracurricular, engagement_score, study_attendance_interaction]])
pred_example = model.predict(example)[0]
print(f"\nExample prediction (study_hours={example_study_hours}, attendance_pct={example_attendance}, extracurricular_count={example_extracurricular}): GPA ~ {pred_example:.2f}")

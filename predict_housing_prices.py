# ==============================================================================
# California Housing Price Prediction Plan
# ==============================================================================
# - This script uses scikit-learn's built-in California Housing dataset for reproducibility.
# - It follows a complete machine learning pipeline: data loading, cleaning, EDA,
#   feature engineering, model training, evaluation, and model saving.
# - Each section includes comments to explain the purpose of the code.

# ==============================================================================
# Initial Planning and Setup: Import Libraries
# ==============================================================================
print("--- Initializing: Importing Libraries ---")
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import pickle
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# Create Directories for Outputs
# ==============================================================================
# Description: This ensures that the 'figure' and 'model' directories exist
# before we try to save any files to them. This makes the script self-contained.
# ==============================================================================
FIGURE_DIR = 'figure'
MODEL_DIR = 'model'
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
print(f"Directory '{FIGURE_DIR}' ensured to exist.")
print(f"Directory '{MODEL_DIR}' ensured to exist.")

# ==============================================================================
# Step 1: Data Loading and Cleaning
# ==============================================================================
print("\n--- Step 1: Data Loading and Cleaning ---")

# Load the dataset
print("Loading California Housing dataset...")
housing = fetch_california_housing()

# Prepare the data by converting it into a pandas DataFrame
dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset['Price'] = housing.target
print("Dataset loaded into pandas DataFrame.")

# Check for missing values
print("Checking for missing values...")
if dataset.isnull().sum().sum() == 0:
    print("No missing values found.")
else:
    print("Missing values detected. Imputation may be needed.")

# ==============================================================================
# Step 2: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n--- Step 2: Exploratory Data Analysis (EDA) ---")

# Generate and save the correlation heatmap
print("Generating and saving correlation heatmap...")
plt.figure(figsize=(10, 8))
sns.heatmap(dataset.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlation Heatmap (Raw Data)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_DIR, 'correlation_heatmap.jpg'))
plt.close() # Close plot to prevent display in script mode
print(f"Heatmap saved to '{os.path.join(FIGURE_DIR, 'correlation_heatmap.jpg')}'")

# Generate and save a boxplot to detect outliers
print("Generating and saving boxplot for raw data...")
fig, ax = plt.subplots(figsize=(15,15))
sns.boxplot(data=dataset, ax=ax)
plt.title('Boxplot of Features (Raw Data)')
plt.savefig(os.path.join(FIGURE_DIR, "boxPlot-RawData.jpg"))
plt.close()
print(f"Raw data boxplot saved to '{os.path.join(FIGURE_DIR, 'boxPlot-RawData.jpg')}'")

# Detect and cap extreme outliers using the IQR method
print("Handling outliers using the IQR method...")
numeric_cols = dataset.select_dtypes(include=np.number).columns
q1 = dataset[numeric_cols].quantile(0.25)
q3 = dataset[numeric_cols].quantile(0.75)
iqr = q3 - q1
lower_bounds = q1 - 1.5 * iqr
upper_bounds = q3 + 1.5 * iqr

# Display outlier counts before clipping
outlier_counts = ((dataset[numeric_cols] < lower_bounds) | (dataset[numeric_cols] > upper_bounds)).sum().sort_values(ascending=False)
print("Suspected outliers per feature before clipping:")
print(outlier_counts.to_frame(name="suspected_outliers"))

# Clip the data
dataset[numeric_cols] = dataset[numeric_cols].clip(lower=lower_bounds, upper=upper_bounds, axis=1)
print("Outliers have been clipped.")

# Generate and save a boxplot after outlier clipping to verify the result
print("Generating and saving boxplot for cleaned data...")
fig, ax = plt.subplots(figsize=(15,15))
sns.boxplot(data=dataset, ax=ax)
plt.title('Boxplot of Features After Outlier Clipping')
plt.savefig(os.path.join(FIGURE_DIR, "boxPlot-after-clipping.jpg"))
plt.close()
print(f"Cleaned data boxplot saved to '{os.path.join(FIGURE_DIR, 'boxPlot-after-clipping.jpg')}'")

# ==============================================================================
# Step 3: Feature Engineering
# ==============================================================================
print("\n--- Step 3: Feature Engineering ---")

# Create new ratio-based features
print("Creating new ratio-based features...")
dataset['RoomsPerPerson'] = dataset['AveRooms'] / dataset['AveOccup']
dataset['BedroomsPerRoom'] = dataset['AveBedrms'] / dataset['AveRooms']
dataset['IncomePerOccupant'] = dataset['MedInc'] / dataset['AveOccup']

# Handle multicollinearity by dropping the redundant 'AveBedrms' column
print("Dropping 'AveBedrms' to reduce multicollinearity...")
dataset.drop('AveBedrms', axis=1, inplace=True)

# Handle potential inf/NaN values created during division
dataset.replace([np.inf, -np.inf], np.nan, inplace=True)
dataset.fillna(dataset.median(), inplace=True)

# Reorder columns to place the target variable at the end
ordered_cols = [col for col in dataset.columns if col != 'Price']
dataset = dataset[ordered_cols + ['Price']]
print("Feature engineering complete.")

# Split the data into independent (X) and dependent (y) features
X = dataset.iloc[:,:-1]
y = dataset.iloc[:,-1]

# Split the data into training and test sets
print("Splitting data into training (70%) and test (30%) sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Normalize the feature data
print("Scaling features using StandardScaler (fit on training data only)...")
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

# Save the scaler object for future use
scaler_path = os.path.join(MODEL_DIR, 'scaling_new.pkl')
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"Scaler saved to '{scaler_path}'")

# ==============================================================================
# Step 4: Model Building
# ==============================================================================
print("\n--- Step 4: Model Building ---")

# 1. Linear Regression (Baseline)
print("Training Linear Regression model...")
regression = LinearRegression()
regression.fit(X_train_norm, y_train)

# 2. Random Forest Regressor
print("Training Random Forest model...")
forest = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
forest.fit(X_train_norm, y_train)

# 3. Gradient Boosting Regressor
print("Training Gradient Boosting model...")
gboost = GradientBoostingRegressor(random_state=42)
gboost.fit(X_train_norm, y_train)

print("All models trained successfully.")

# ==============================================================================
# Step 5: Model Evaluation
# ==============================================================================
print("\n--- Step 5: Model Evaluation ---")

# Make predictions on the test set
reg_pred = regression.predict(X_test_norm)
forest_pred = forest.predict(X_test_norm)
gboost_pred = gboost.predict(X_test_norm)

# Function to summarize model performance
def summarize_model(name, y_true, y_pred):
    return {
        'Model': name,
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': mean_squared_error(y_true, y_pred) ** 0.5,
        'R^2': r2_score(y_true, y_pred)
    }

# Create and display the comparison table
comparison_df = pd.DataFrame([
    summarize_model('Linear Regression', y_test, reg_pred),
    summarize_model('Random Forest', y_test, forest_pred),
    summarize_model('Gradient Boosting', y_test, gboost_pred)
]).sort_values('RMSE')

print("Model Performance Comparison on Test Set:")
print(comparison_df.to_string(index=False))

# ==============================================================================
# Step 6: Model Saving
# ==============================================================================
print("\n--- Step 6: Model Saving ---")

# Store models to easily retrieve the best one
model_store = {
    'Linear Regression': regression,
    'Random Forest': forest,
    'Gradient Boosting': gboost
}

# Identify the best model based on the lowest RMSE
best_model_name = comparison_df.iloc[0]['Model']
best_model = model_store[best_model_name]
print(f"The best performing model is: {best_model_name}")

# Save the best model to the 'model' directory
model_path = os.path.join(MODEL_DIR, 'best_house_price_model.joblib')
joblib.dump(best_model, model_path)
print(f"Best model saved to '{model_path}'")

# ==============================================================================
# Example of Loading and Using the Saved Model
# ==============================================================================
print("\n--- Example Prediction with Saved Model ---")

# Load the model and scaler
loaded_model = joblib.load(model_path)
loaded_scaler = pickle.load(open(scaler_path, 'rb'))

# Prepare a sample data point for prediction (using the first row of original data)
sample = pd.DataFrame(housing.data[0].reshape(1, -1), columns=housing.feature_names)

# Engineer the features for the sample
sample['RoomsPerPerson'] = sample['AveRooms'] / sample['AveOccup']
sample['BedroomsPerRoom'] = sample['AveBedrms'] / sample['AveRooms']
sample['IncomePerOccupant'] = sample['MedInc'] / sample['AveOccup']
sample.drop('AveBedrms', axis=1, inplace=True)

# Ensure column order matches the training data
sample = sample[X.columns]

# Scale the sample
sample_norm = loaded_scaler.transform(sample)

# Make the prediction
prediction = loaded_model.predict(sample_norm)

print(f"Sample Data (first row of dataset):\n{sample.to_string(index=False)}")
print(f"\nPredicted Price for the sample: ${prediction[0] * 100000:.2f}")

print("\n--- Script Finished Successfully ---")
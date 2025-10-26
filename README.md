# Project: Predicting California Housing Prices

## Objective
The goal of this project is to build a complete machine learning pipeline to predict housing prices using the California Housing dataset. The project covers data loading, cleaning, exploratory data analysis, feature engineering, model building, evaluation, and saving the final model.

---

## Table of Contents

1.  [Approach and Assumptions](#approach-and-assumptions)
2.  [Tools and Libraries](#tools-and-libraries)
3.  [How to Run the Project (From ZIP File)](#how-to-run-the-project-from-zip-file)
    -   [Prerequisites](#prerequisites)
    -   [Setup Option A: Using `uv` (Recommended)](#setup-option-a-using-uv-recommended)
    -   [Setup Option B: Using Python's `venv`](#setup-option-b-using-pythons-venv)
4.  [Summary of Model Performance](#summary-of-model-performance)
5.  [File Descriptions](#file-descriptions)
6.  [Bonus Task: Streamlit App](#bonus-task-streamlit-app)

---

## Approach and Assumptions

The project was executed in a step-by-step manner to ensure a robust and well-documented pipeline.

1.  **Data Loading and Cleaning**:
    -   The California Housing dataset was loaded directly from `scikit-learn` for reproducibility.
    -   An initial check confirmed that there were **no missing values**, so no imputation was necessary.
    -   **Assumption**: Extreme values in features like `Population`, `AveRooms`, and `AveOccup` were treated as outliers. The **Interquartile Range (IQR) method** was used to handle these by **clipping** them at the upper and lower bounds.

2.  **Exploratory Data Analysis (EDA)**:
    -   A correlation heatmap was generated to identify relationships between features, which revealed multicollinearity between `AveRooms` and `AveBedrms`.
    -   `MedInc` (Median Income) was identified as the feature most strongly correlated with the `Price` target.
    -   Boxplots were used to visually confirm the presence of outliers before and after the cleaning step.

3.  **Feature Engineering**:
    -   New ratio-based features (`RoomsPerPerson`, `BedroomsPerRoom`, `IncomePerOccupant`) were created to capture more complex relationships.
    -   To address multicollinearity, the `AveBedrms` column was **dropped** after creating the `BedroomsPerRoom` ratio, as `AveRooms` had a stronger correlation with the target.
    -   The data was scaled using `StandardScaler` to ensure all features are on a common scale.

4.  **Model Building**:
    -   Three regression models were trained: **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor**.
    -   The data was split into a 70% training set and a 30% test set. The scaler was fit **only on the training data** to prevent data leakage.

5.  **Model Evaluation**:
    -   Models were evaluated on the unseen test set using MAE, RMSE, and R-squared (R²).
    -   The **Random Forest Regressor** was identified as the best-performing model.

6.  **Model Saving**:
    -   The trained `RandomForestRegressor` model was saved to `model/best_house_price_model.joblib`.
    -   The `StandardScaler` object was saved to `model/scaling_new.pkl`.

---

## Tools and Libraries

-   **Language**: Python 3.10+
-   **Core Libraries**:
    -   `pandas` & `numpy`: For data manipulation.
    -   `scikit-learn`: For the dataset, preprocessing, models, and metrics.
    -   `matplotlib` & `seaborn`: For data visualization.
-   **Model Persistence**: `joblib` and `pickle`.
-   **Web App (Bonus)**: `streamlit`.
-   **Environment Management**: `venv` (standard Python) or `uv` (for faster performance).

---

## How to Run the Project (From ZIP File)

Follow these instructions to set up and run the project after extracting the submitted ZIP file.

### Prerequisites

-   Python 3.10 or newer installed on your system.
-   A tool to unzip the project archive.

### Setup Option A: Using `uv` (Recommended for Speed)

`uv` is a very fast, modern package installer and virtual environment manager.

1.  **Extract the ZIP File**:
    Unzip the submitted `your_project_name.zip` file. This will create a project folder.

2.  **Navigate into the Project Directory**:
    Open your terminal or command prompt and change into the extracted folder:
    ```bash
    cd your_project_folder
    ```

3.  **Install `uv`** (if you don't have it):
    ```bash
    pip install uv
    ```

4.  **Create and Activate Virtual Environment**:
    ```bash
    uv venv
    source .venv/bin/activate  # On macOS/Linux
    # .venv\Scripts\activate    # On Windows
    ```

5.  **Install Required Packages**:
    ```bash
    uv pip install -r requirements.txt
    ```

6.  **Proceed to [Running the Scripts](#running-the-scripts)**.

### Setup Option B: Using Python's `venv` (Standard Method)

This method uses the virtual environment tool that comes with Python.

1.  **Extract the ZIP File**:
    Unzip the submitted `your_project_name.zip` file.

2.  **Navigate into the Project Directory**:
    Open your terminal or command prompt and change into the extracted folder:
    ```bash
    cd your_project_folder
    ```

3.  **Create a Virtual Environment**:
    ```bash
    python -m venv venv
    ```

4.  **Activate the Virtual Environment**:
    ```bash
    source venv/bin/activate  # On macOS/Linux
    # venv\Scripts\activate    # On Windows
    ```

5.  **Install Required Packages**:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Scripts

Once your environment is set up and activated:

1.  **Run the Training Pipeline Script**:
    This script will perform all data processing and model training, saving the output artifacts (figures and models) into their respective folders.
    ```bash
    python predict_housing_prices.py
    ```
    *Alternatively, you can open and run the cells in the **`predict_housing_prices.ipynb`** Jupyter Notebook.*

2.  **Run the Streamlit App (Bonus Task)**:
    Launch the interactive web application with this command.
    ```bash
    streamlit run app.py
    ```
    This will open a new tab in your web browser where you can interact with the model.

---

## Summary of Model Performance

The three models were evaluated on the test set. The Random Forest model was selected as the best performer.

| Model               | MAE      | RMSE     | R²       |
| ------------------- | -------- | -------- | -------- |
| **Random Forest**   | 0.302760 | 0.468000 | 0.826968 |
| Gradient Boosting   | 0.359184 | 0.519866 | 0.786491 |
| Linear Regression   | 0.458896 | 0.625524 | 0.690884 |

---

## File Descriptions

-   `predict_housing_prices.ipynb`: The Jupyter Notebook containing the step-by-step code, markdown explanations, and outputs for the entire project.
-   `predict_housing_prices.py`: A clean Python script version of the notebook for executing the pipeline from the command line.
-   `app.py`: The Streamlit application script for the interactive web demo.
-   `README.md`: This file.
-   `requirements.txt`: A list of all Python libraries required to run the project.
-   `model/`: This directory contains the saved machine learning model and scaler.
    -   `best_house_price_model.joblib`: The trained and saved Random Forest model.
    -   `scaling_new.pkl`: The saved `StandardScaler` object.
-   `figure/`: This directory contains the visualizations generated during EDA.

---

## Bonus Task: Streamlit App

An interactive web application was built using Streamlit to provide a user-friendly interface for the trained model. Users can adjust sliders for each feature, and the app will provide a real-time price prediction. This demonstrates the practical application of the saved model and preprocessing pipeline.


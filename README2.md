# California Housing Price Predictor 🏡

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange?style=for-the-badge&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30-red?style=for-the-badge&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)

A complete machine learning pipeline to predict housing prices in California, featuring data cleaning, feature engineering, model comparison, and an interactive web application built with Streamlit.

---

## 📋 Project Overview

This project tackles the classic California Housing dataset to predict median house values. It demonstrates a full, end-to-end machine learning workflow, including:

1.  **Data Loading and Cleaning**: Loading the dataset and handling outliers using the robust IQR method.
2.  **Exploratory Data Analysis (EDA)**: Visualizing feature correlations and distributions to guide preprocessing.
3.  **Feature Engineering**: Creating insightful ratio-based features and resolving multicollinearity.
4.  **Model Building**: Training and comparing three different regression models (Linear Regression, Random Forest, Gradient Boosting).
5.  **Model Evaluation**: Identifying the best model based on MAE, RMSE, and R-squared metrics.
6.  **Model Deployment**: Serving the best model (Random Forest) via an interactive Streamlit web application.

---

## ✨ Live Demo: Streamlit App

An interactive web application was built to provide a user-friendly interface for the trained model. Users can adjust sliders for various housing features and receive a real-time price prediction.

*(Optional: Add a GIF or a screenshot of your running Streamlit app here)*
`![Streamlit App Demo](demo.gif)`

---

## 🚀 Getting Started

Follow these instructions to set up and run the project locally from the GitHub repository.

### Prerequisites

-   Python 3.10 or newer
-   Git
-   `uv` (a fast Python package installer, recommended) or `pip`

### 1. Clone the Repository

Open your terminal and clone the repository using the following command:

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```
*(Replace `your-username/your-repo-name` with the actual URL of your GitHub repository)*

### 2. Set Up a Virtual Environment and Install Dependencies

Choose one of the following methods to create an isolated environment for the project.

#### Option A: Using `uv` (Recommended for Speed)

```bash
# Install uv if you don't have it
pip install uv

# Create and activate the virtual environment
uv venv
source .venv/bin/activate  # On macOS/Linux
# .venv\Scripts\activate    # On Windows

# Install dependencies
uv pip install -r requirements.txt
```

#### Option B: Using Python's `venv` (Standard Method)

```bash
# Create the virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate    # On Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Project

You can either run the training pipeline from scratch or go straight to running the web app, as the pre-trained models are included in the `model/` directory.

#### To Run the Full Training Pipeline:

This script will perform all data cleaning, feature engineering, model training, and will save the final model and scaler to the `model/` directory.

```bash
python predict_housing_prices.py
```
*(Alternatively, you can explore the process step-by-step in `predict_housing_prices.ipynb` if you have Jupyter installed: `pip install jupyterlab`)*

#### To Run the Streamlit Web App:

This command launches the interactive application in your browser.

```bash
streamlit run app.py
```

---

## 📊 Model Performance

Three regression models were trained and evaluated. The **Random Forest Regressor** was selected as the final model due to its superior performance on all key metrics.

| Model               | MAE      | RMSE     | R²       |
| ------------------- | -------- | -------- | -------- |
| **Random Forest**   | 0.302760 | 0.468000 | 0.826968 |
| Gradient Boosting   | 0.359184 | 0.519866 | 0.786491 |
| Linear Regression   | 0.458896 | 0.625524 | 0.690884 |

---

## 📂 Repository Structure

```
├── model/
│   ├── best_house_price_model.joblib   # Saved Random Forest model
│   └── scaling_new.pkl                 # Saved StandardScaler object
├── figure/
│   ├── correlation_heatmap.jpg         # EDA artifact
│   └── ...                             # Other generated plots
├── .gitignore
├── app.py                              # Streamlit application script
├── predict_housing_prices.ipynb        # Jupyter Notebook with detailed steps
├── predict_housing_prices.py           # Executable Python script for the pipeline
├── README.md                           # This file
└── requirements.txt                    # Required Python packages
```

---

## 🛠️ Tools and Libraries

-   **Python 3.10**
-   **Pandas & NumPy** for data manipulation
-   **Scikit-learn** for modeling and preprocessing
-   **Matplotlib & Seaborn** for visualization
-   **Joblib & Pickle** for model persistence
-   **Streamlit** for the web application

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
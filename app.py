# app.py

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os

# ==============================================================================
# Load the Saved Model and Scaler
# ==============================================================================
# Description: This section loads the pre-trained RandomForest model and the
# StandardScaler from the saved files. These are necessary to make predictions
# on new user input. Using a try-except block makes the app more robust by
# handling potential FileNotFoundError if the model files are missing.
# ==============================================================================
try:
    # Construct the paths to the model and scaler files
    model_path = os.path.join('model', 'best_house_price_model.joblib')
    scaler_path = os.path.join('model', 'scaling_new.pkl')
    
    # Load the model and scaler
    model = joblib.load(model_path)
    scaler = pickle.load(open(scaler_path, 'rb'))
except FileNotFoundError:
    st.error("Model or scaler file not found. Please make sure 'best_house_price_model.joblib' and 'scaling_new.pkl' are in the 'model/' directory.")
    st.stop() # Stop the app if files are not found

# ==============================================================================
# Define the Web Application Interface
# ==============================================================================
# Description: This is the main part of the Streamlit app.
# - st.title(): Sets the main title of the web page.
# - st.sidebar.header(): Creates a header in the sidebar for user inputs.
# - st.sidebar.slider() and st.sidebar.number_input(): Create interactive
#   widgets for users to input the feature values for a house.
# ==============================================================================

# Set the title of the app
st.title('California House Price Prediction')
st.write("This app predicts the median house value for a district in California based on your inputs.")

# ==============================================================================
# Sidebar for User Input
# ==============================================================================
# Description: Group user inputs in the sidebar for a clean interface.
# ==============================================================================
st.sidebar.header('🏠 Input Features')

# Grouping inputs for better organization
st.sidebar.subheader('District Demographics')
med_inc = st.sidebar.slider('Median Income ($10k)', 0.5, 8.0, 3.5)
population = st.sidebar.slider('District Population', 3.0, 3100.0, 1166.0)

st.sidebar.subheader('Housing Characteristics')
house_age = st.sidebar.slider('Median House Age', 1.0, 52.0, 29.0)
ave_rooms = st.sidebar.slider('Average Rooms per Household', 1.0, 8.5, 5.2)
ave_occup = st.sidebar.slider('Average Occupancy per Household', 1.0, 4.5, 2.8)

st.sidebar.subheader('Geographical Location')
latitude = st.sidebar.slider('Latitude', 32.5, 42.0, 34.2)
longitude = st.sidebar.slider('Longitude', -124.0, -114.0, -118.5)

# ==============================================================================
# Preprocess User Input and Make Prediction
# ==============================================================================
# Description: This section takes the user's input, applies the same feature
# engineering and scaling steps used during training, and then feeds the
# processed data to the loaded model to get a price prediction.
# ==============================================================================

# Create a dictionary from the user inputs
input_data = {
    'MedInc': med_inc,
    'HouseAge': house_age,
    'AveRooms': ave_rooms,
    'Population': population,
    'AveOccup': ave_occup,
    'Latitude': latitude,
    'Longitude': longitude,
}

# Convert the dictionary to a pandas DataFrame
input_df = pd.DataFrame([input_data])

st.subheader('User Input Features')
st.write(input_df)

# Perform the same feature engineering as in the notebook
# This is a critical step to ensure consistency.
input_df['RoomsPerPerson'] = input_df['AveRooms'] / input_df['AveOccup']
input_df['BedroomsPerRoom'] = 0.21 # Use a reasonable default, as we don't ask for AveBedrms
input_df['IncomePerOccupant'] = input_df['MedInc'] / input_df['AveOccup']

# Reorder columns to match the training data order (excluding the dropped AveBedrms)
# This is crucial for the scaler to work correctly.
feature_order = [
    'MedInc', 'HouseAge', 'AveRooms', 'Population', 'AveOccup', 
    'Latitude', 'Longitude', 'RoomsPerPerson', 'BedroomsPerRoom', 
    'IncomePerOccupant'
]
input_df = input_df[feature_order]

# Scale the input data using the loaded scaler
scaled_input = scaler.transform(input_df)

# Make the prediction using the loaded model
prediction = model.predict(scaled_input)

# ==============================================================================
# Display the Prediction
# ==============================================================================
# Description: The final predicted price is displayed to the user in a clear
# and easy-to-understand format.
# ==============================================================================

st.subheader('Predicted House Price')
# The model predicts the price in hundreds of thousands of dollars, so we multiply by 100,000
predicted_price = prediction[0] * 100000
st.write(f"**${predicted_price:,.2f}**")

st.info("This prediction is generated by a Random Forest model. The model's R² score on test data is approximately 0.83.", icon="💡")

# Add an expander for more technical details if the user is interested
with st.expander("Show Technical Details"):
    st.write("The following is the scaled input data that was fed into the model after preprocessing:")
    st.dataframe(pd.DataFrame(scaled_input, columns=feature_order))
    st.write("Model Used: RandomForestRegressor")
    st.write("Note on `BedroomsPerRoom`: As `AveBedrms` was dropped during training to handle multicollinearity, a default median ratio is used for this engineered feature.")
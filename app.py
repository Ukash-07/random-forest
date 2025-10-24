import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Set page configuration
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# Add title and description
st.title("Customer Churn Prediction App")
st.write("This app predicts customer churn using Random Forest algorithm")

@st.cache_data
def load_data():
    # Load the dataset
    df = pd.read_csv('random forest.csv')
    return df

# Load the data
df = load_data()

# Data preprocessing
def preprocess_data(df):
    # Create a copy of the dataframe
    df_processed = df.copy()
    
    # Initialize LabelEncoder
    le = LabelEncoder()
    
    # List of categorical columns (update these based on your actual columns)
    categorical_columns = df.select_dtypes(include=['object']).columns
    
    # Encode categorical variables
    for column in categorical_columns:
        df_processed[column] = le.fit_transform(df_processed[column])
    
    return df_processed

# Preprocess the data
df_processed = preprocess_data(df)

# Split features and target
X = df_processed.drop('Churn', axis=1)
y = df_processed['Churn']

# Train the model
@st.cache_resource
def train_model(X, y):
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train the model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    return rf_model, X_train.columns

# Train the model
model, feature_names = train_model(X, y)

# Create the prediction interface
st.sidebar.header("Customer Information")

# Create input fields for each feature
input_data = {}
for feature in feature_names:
    if df[feature].dtype == 'object':
        # For categorical variables, create a selectbox
        unique_values = df[feature].unique()
        input_data[feature] = st.sidebar.selectbox(f"Select {feature}", unique_values)
    else:
        # For numerical variables, create a number input
        min_val = float(df[feature].min())
        max_val = float(df[feature].max())
        input_data[feature] = st.sidebar.number_input(f"Enter {feature}", min_value=min_val, max_value=max_val, value=float(df[feature].mean()))

# Create prediction button
if st.sidebar.button("Predict Churn"):
    # Prepare input data for prediction
    input_df = pd.DataFrame([input_data])
    
    # Preprocess input data
    input_processed = preprocess_data(input_df)
    
    # Make prediction
    prediction = model.predict(input_processed)
    probability = model.predict_proba(input_processed)
    
    # Display results
    st.subheader("Prediction Results")
    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to churn!")
        st.write(f"Probability of churning: {probability[0][1]:.2%}")
    else:
        st.success("✅ Customer is likely to stay!")
        st.write(f"Probability of staying: {probability[0][0]:.2%}")

    # Display feature importance
    st.subheader("Feature Importance")
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    st.bar_chart(feature_importance.set_index('Feature'))

# Add some information about the model
st.sidebar.markdown("---")
st.sidebar.subheader("Model Information")
st.sidebar.write("Model: Random Forest Classifier")
st.sidebar.write("Number of features:", len(feature_names))

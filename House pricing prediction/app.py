import streamlit as st
import pandas as pd
import joblib

# Loading Model and Columns
@st.cache_resource
def load_resources():
    model = joblib.load('model.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, model_columns

model, model_columns = load_resources()

# App Interface
st.set_page_config(page_title="Indian House Price Predictor", page_icon="🏡")
st.title("🏡 Indian House Price Predictor")
st.write("Select a city and enter the features of a house to get an estimated price in Rupees.")

# Input by User

cities = ['Bangalore', 'Chennai', 'Delhi', 'Hyderabad', 'Kolkata', 'Mumbai']
city = st.selectbox("Select the City", cities)

col1, col2 = st.columns(2)

with col1:
    area = st.slider("Area (sq ft)", 500, 5000, 1500)
    bedrooms = st.slider("Number of Bedrooms (BHK)", 1, 6, 2)
    resale = st.selectbox("Is it a Resale?", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')

with col2:
    gym = st.selectbox("Gymnasium", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    pool = st.selectbox("Swimming Pool", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
    security = st.selectbox("24x7 Security", [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')


# Prediction Logic
if st.button("Predict Price", type="primary"):
    # Create a dataframe with all the necessary columns, initialized to zero
    input_data = pd.DataFrame(columns=model_columns)
    input_data.loc[0] = 0

    # Fill in the user's input
    input_data['Area'] = area
    input_data['No. of Bedrooms'] = bedrooms
    input_data['Resale'] = resale
    input_data['Gymnasium'] = gym
    input_data['SwimmingPool'] = pool
    input_data['24X7Security'] = security
    
    # Handle the one-hot encoded city column
    city_column_name = f'City_{city}'
    if city_column_name in input_data.columns:
        input_data[city_column_name] = 1
        
    # prediction
    prediction = model.predict(input_data)
    predicted_price = int(prediction[0])
    
    # result
    st.metric(label=f"Predicted Price in {city}", value=f"₹ {predicted_price:,}")
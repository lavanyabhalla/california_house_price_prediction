import streamlit as st
import pandas as pd
import random
import pickle
import time

# Title
col = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']

st.title('California House Price Prediction')

st.write(
    'This project builds a model to predict median house values in California. '
    'Given district-level features like income, house age, and occupancy, the model '
    'predicts housing prices. The dataset contains information for 20,640 districts.'
)

st.image('https://www.yourmoney.com/wp-content/uploads/sites/3/2022/03/house-prices-scaled.jpg')

st.header('Model of housing prices to predict median house values in California', divider=True)
st.subheader('Enter the following values to predict price:')

st.sidebar.title('Select house features 🏘️')
st.sidebar.image('https://images.pexels.com/photos/106399/pexels-photo-106399.jpeg')

# Read dataset
temp_df = pd.read_csv('california.csv')
random.seed(52)

all_values = []
for i in col:
    min_value, max_value = temp_df[i].agg(['min', 'max'])
    var = st.sidebar.slider(
        f'Select {i}', float(min_value), float(max_value), float(random.uniform(min_value, max_value))
    )
    all_values.append(var)

# Load scaler and model
with open('scaler.pkl', 'rb') as f:
    ss = pickle.load(f)

with open('House_Price_Pred_Ridge_Model.pkl', 'rb') as f:
    housepredict = pickle.load(f)

final_value = ss.transform([all_values])
price =

    

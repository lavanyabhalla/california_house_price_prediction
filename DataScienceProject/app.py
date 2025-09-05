import streamlit as st
import pandas as pd
import random 
from sklearn.preprocessing import StandardScaler
import pickle 
import time 
import requests

# Title 
col = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']

st.title('California House Price Prediction')

st.write('The project aims at building a model of housing prices to predict median house values in California using the provided dataset. This model should learn from the data and be able to predict the median housing price in any district, given all the other metrics. Districts or block groups are the smallest geographical units for which the US Census Bureau publishes sample data (a block group typically has a population of 600 to 3,000 people). There are 20,640 districts in the project dataset.')

st.image('https://www.yourmoney.com/wp-content/uploads/sites/3/2022/03/house-prices-scaled.jpg')

st.header('Model of housing prices to predict median house values in California', divider=True)

st.subheader('''User Must Enter Given Values to Predict Price:''')

st.sidebar.title('Select house features🏘️')

st.sidebar.image('https://images.pexels.com/photos/106399/pexels-photo-106399.jpeg')

# ✅ Load CSV directly from GitHub (raw file link)
url_csv = "https://raw.githubusercontent.com/lavanyabhalla/california_house_price_prediction/main/DataScienceProject/california.csv"
temp_df = pd.read_csv(url_csv)

random.seed(52)

all_values = []
for i in temp_df[col]:
    min_value, max_value = temp_df[i].agg(['min','max'])
    var = st.sidebar.slider(f'Select {i} range', int(min_value), int(max_value), random.randint(int(min_value), int(max_value)))
    all_values.append(var)

ss = StandardScaler()
ss.fit(temp_df[col])

final_value = ss.transform([all_values])

# ✅ Load model from GitHub
url_model = "https://raw.githubusercontent.com/lavanyabhalla/california_house_price_prediction/main/DataScienceProject/House_Price_Pred_Ridge_Model.pkl"
response = requests.get(url_model)
with open("House_Price_Pred_Ridge_Model.pkl", "wb") as f:
    f.write(response.content)

with open("House_Price_Pred_Ridge_Model.pkl", "rb") as f:
    housepredict = pickle.load(f)

price = housepredict.predict(final_value)[0]

st.write(pd.DataFrame(dict(zip(col, all_values)), index=[1]))

progress_bar = st.progress(0)
placeholder = st.empty()
placeholder.write('Predicting Price')
place = st.empty()
place.image('https://upload.wikimedia.org/wikipedia/commons/b/b1/Loading_icon.gif', width=100)

if price > 0:
    for i in range(100):
        time.sleep(0.02)
        progress_bar.progress(i+1)
    body = f'Predicted median house price: $ {round(price,2)} Thousand Dollars'
    placeholder.empty()
    place.empty()
    st.success(body)
else:
    body = 'Invalid House Values'
    st.warning(body)

    

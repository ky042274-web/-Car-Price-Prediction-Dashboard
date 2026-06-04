import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, r2_score



# ---------------------------
# Page Setting
# ---------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

# ---------------------------
# Background + CSS
# ---------------------------

st.markdown(
"""
<style>

.stApp {

    background-image:
    linear-gradient(
        rgba(0,0,0,0.55),
        rgba(0,0,0,0.55)
    ),
    url("car_bg.png");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;

}

/* MAIN TITLE */

h1 {

    color:#111827 !important;

    text-align:center;

    font-size:45px;

    font-weight:800;

    text-shadow:none !important;

}



/* Sub heading */

h2 {

    color:#111827 !important;

    font-weight:700;

}



/* Normal text */

p {

    color:white !important;

}



label {

    color:white !important;

}



/* Cards */

div[data-testid="metric-container"] {

    background:

    rgba(255,255,255,0.18);

    backdrop-filter:blur(12px);

    padding:20px;

    border-radius:18px;

    border:

    1px solid rgba(255,255,255,0.3);

}



/* dataframe */

div[data-testid="stDataFrame"] {

    background:

    rgba(255,255,255,0.9);

    border-radius:15px;

}





/* Success message */

div[data-testid="stAlert"] {

    background:

    rgba(80,180,120,0.35);

    border-radius:15px;

}





/* Input */

div[data-baseweb="input"] input {

    background:white;

    border-radius:10px;

}





/* Button */

.stButton>button {


    background:

    linear-gradient(
    90deg,
    #00c6ff,
    #0072ff
    );


    color:white;

    width:100%;

    height:45px;

    border-radius:12px;

    font-size:18px;

    font-weight:bold;

}



.stButton>button:hover {


    background:#00aaff;

    color:white;


}



</style>
""",
unsafe_allow_html=True
)



# ---------------------------
# Title
# ---------------------------

st.title("🚗 Car Price Prediction Dashboard")

st.write(
"""
AI Based Car Price Prediction using Random Forest Regression
"""
)





# ---------------------------
# Load Dataset
# ---------------------------


df = pd.read_csv("carprice.csv")



st.subheader("📌 Dataset Preview")

st.dataframe(
    df.head(),
    use_container_width=True
)





# ---------------------------
# Cleaning
# ---------------------------


df = df.replace("?",np.nan)


for col in df.columns:

    try:

        df[col] = pd.to_numeric(df[col])

    except:

        pass



df = df.dropna()





# Encoding

encoder = LabelEncoder()


for col in df.select_dtypes(include="object").columns:

    df[col] = encoder.fit_transform(df[col])



st.success(
    "✅ Dataset Cleaned Successfully"
)





# ---------------------------
# Model Training
# ---------------------------


X = df.drop(
    "price",
    axis=1
)


y = df["price"]




X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42

)





model = RandomForestRegressor(

    n_estimators=100,

    random_state=42

)



model.fit(
    X_train,
    y_train
)





# Prediction


prediction = model.predict(
    X_test
)






# ---------------------------
# Model Performance
# ---------------------------


st.subheader(
    "📊 Model Performance"
)



r2 = r2_score(
    y_test,
    prediction
)


mae = mean_absolute_error(
    y_test,
    prediction
)



c1,c2 = st.columns(2)



c1.metric(
    "R2 Score %",
    round(r2*100,2)
)



c2.metric(
    "MAE",
    round(mae,2)
)







# ---------------------------
# Feature Importance
# ---------------------------


st.subheader(
    "⭐ Feature Importance"
)



importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":
    model.feature_importances_

})



importance = importance.sort_values(

    "Importance",
    ascending=False

)



fig,ax = plt.subplots(
    figsize=(10,5)
)



ax.bar(

    importance["Feature"],

    importance["Importance"]

)



plt.xticks(
    rotation=45
)



st.pyplot(fig)








# ---------------------------
# User Input
# ---------------------------


st.subheader(
    "🚘 Enter Car Details"
)



input_data = {}



for col in X.columns:


    input_data[col] = st.number_input(

        col,

        float(X[col].min()),

        float(X[col].max()),

        float(X[col].mean())

    )





input_df = pd.DataFrame(
    [input_data]
)





# ---------------------------
# Prediction Button
# ---------------------------


if st.button(
    "🔮 Predict Car Price"
):


    result = model.predict(
        input_df
    )


    st.success(

        f"Estimated Car Price : ₹ {round(result[0],2)}"

    )






# ---------------------------
# Chart
# ---------------------------


st.subheader(
    "📈 Actual vs Predicted Price"
)



chart = pd.DataFrame({

    "Actual":y_test.values,

    "Predicted":prediction

})



st.line_chart(chart)
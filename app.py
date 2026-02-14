import gradio as gr
import pandas as pd
import pickle
import numpy as np


# =========================
# Load Trained Pipeline
# =========================

with open("Ads_rf_pipeline.pkl","rb") as file:
    model=pickle.load(file)


# =========================
# Prediction Function
# =========================
def predict_purchase(gender,age,salary):
    input_df=pd.DataFrame([[
        gender,age,salary
    ]],
    columns=['Gender','Age','EstimatedSalary']
    )

    #prediction
    prediction=model.predict(input_df)[0]

    if prediction == 1:
        return "🟢 Customer is likely to PURCHASE the product."
    else:
        return "🔴 Customer is NOT likely to purchase the product."

inputs=[
    gr.Radio(choices=["Male","Female"], label="Gender"),
    gr.Slider(18,100,step=1,label="Age"),
    gr.Number(label="Estimated Salary",value=50000)
]

# =========================
# Gradio Interface
# =========================
app=gr.Interface(
    fn=predict_purchase,
    inputs=inputs,
    outputs=gr.Textbox(label="Prediction Result"),
    title="📊 Social Network Ads Purchase Prediction",
    description="Enter customer details to predict whether they will purchase the product."
)

   
# =========================
# Launch App
# =========================
app.launch()

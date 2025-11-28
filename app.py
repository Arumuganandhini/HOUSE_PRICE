from fastapi import FastAPI
import gradio as gr
import joblib
import pandas as pd

# ✅ Create FastAPI instance
app = FastAPI()

# ✅ Load the trained model
model = joblib.load("house_model.pkl")

# ✅ Define input function
def predict_house_price(area, bedrooms, bathrooms, stories, mainroad,
                        guestroom, basement, hotwaterheating, airconditioning,
                        parking, prefarea, furnishingstatus):
    # Convert input into DataFrame
    data = pd.DataFrame([[
        area, bedrooms, bathrooms, stories, mainroad,
        guestroom, basement, hotwaterheating, airconditioning,
        parking, prefarea, furnishingstatus
    ]], columns=[
        "area", "bedrooms", "bathrooms", "stories", "mainroad",
        "guestroom", "basement", "hotwaterheating", "airconditioning",
        "parking", "prefarea", "furnishingstatus"
    ])

    # Encode yes/no columns (same as training)
    mapping = {"yes": 1, "no": 0, "furnished": 2, "semi-furnished": 1, "unfurnished": 0}
    for col in ["mainroad", "guestroom", "basement", "hotwaterheating",
                "airconditioning", "prefarea"]:
        data[col] = data[col].map(mapping).fillna(0)
    data["furnishingstatus"] = data["furnishingstatus"].map(mapping).fillna(0)

    # ✅ Predict
    prediction = model.predict(data)[0]
    return f"🏠 Estimated Price: ₹{prediction:,.2f}"

# ✅ Gradio Interface
interface = gr.Interface(
    fn=predict_house_price,
    inputs=[
        gr.Number(label="Area (sqft)"),
        gr.Number(label="Bedrooms"),
        gr.Number(label="Bathrooms"),
        gr.Number(label="Stories"),
        gr.Radio(["yes", "no"], label="Main Road"),
        gr.Radio(["yes", "no"], label="Guest Room"),
        gr.Radio(["yes", "no"], label="Basement"),
        gr.Radio(["yes", "no"], label="Hot Water Heating"),
        gr.Radio(["yes", "no"], label="Air Conditioning"),
        gr.Number(label="Parking Spaces"),
        gr.Radio(["yes", "no"], label="Preferred Area"),
        gr.Radio(["furnished", "semi-furnished", "unfurnished"], label="Furnishing Status"),
    ],
    outputs="text",
    title="🏡 House Price Prediction App",
)

# ✅ Root route
@app.get("/")
def home():
    return {"message": "FastAPI + Gradio House Price Prediction App"}

# ✅ Launch Gradio UI
@app.get("/gradio")
def launch_gradio():
    interface.launch(share=False)
    return {"message": "Gradio interface running!"}
# at the end of app.py
if __name__ == "__main__":
    interface.launch(share=False)

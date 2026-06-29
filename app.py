from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

# Load the trained model
MODEL_PATH = "model/tomato_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Class names (alphabetical order from dataset)
class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato_healthy"
]

# Disease info dictionary (now with dosage + spray interval)
disease_info = {
    "Tomato_Bacterial_spot": {
        "pesticides": [
            "Copper-based fungicides",
            "Streptocycline (Streptomycin + Tetracycline)",
            "Oxytetracycline"
        ],
        "recommended_product": "Copper oxychloride / Streptocycline + Copper mixture",
        "dosage": "3 g/L or Streptocycline 0.5 g + Copper oxychloride 2.5 g per litre of water",
        "spray_interval": "Repeat every 7 days",
        "tips": "Avoid overhead irrigation, remove infected leaves, use disease-free seeds."
    },

    "Tomato_Early_blight": {
        "pesticides": [
            "Chlorothalonil",
            "Mancozeb",
            "Copper oxychloride",
            "Azoxystrobin + Tebuconazole"
        ],
        "recommended_product": "Mancozeb / Chlorothalonil",
        "dosage": "2–2.5 g per litre of water",
        "spray_interval": "Repeat every 7–10 days",
        "tips": "Improve air circulation, remove lower leaves, rotate crops."
    },

    "Tomato_Late_blight": {
        "pesticides": [
            "Metalaxyl",
            "Dimethomorph",
            "Cymoxanil + Mancozeb",
            "Fluopicolide"
        ],
        "recommended_product": "Copper oxychloride or Metalaxyl + Mancozeb mixture",
        "dosage": "3 g/L (Copper oxychloride) or 2 g/L (Metalaxyl + Mancozeb mixture)",
        "spray_interval": "Repeat every 5–7 days (fast-spreading disease)",
        "tips": "Avoid leaf wetness, apply fungicides early, destroy infected plants."
    },

    "Tomato_Leaf_Mold": {
        "pesticides": [
            "Chlorothalonil",
            "Copper hydroxide",
            "Potassium bicarbonate",
            "Azoxystrobin"
        ],
        "recommended_product": "Mancozeb / Chlorothalonil / Copper fungicides",
        "dosage": "2.5 g per litre of water",
        "spray_interval": "Repeat every 7–10 days",
        "tips": "Increase ventilation, reduce humidity, use resistant varieties."
    },

    "Tomato_Septoria_leaf_spot": {
        "pesticides": [
            "Chlorothalonil",
            "Ziram",
            "Copper fungicides"
        ],
        "recommended_product": "Chlorothalonil or Copper fungicide",
        "dosage": "2–2.5 g per litre of water",
        "spray_interval": "Repeat every 7–10 days",
        "tips": "Avoid overhead watering, remove debris, rotate tomato crops."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "pesticides": [
            "Abamectin",
            "Spiromesifen",
            "Fenpyroximate",
            "Neem oil"
        ],
        "recommended_product": "Neem oil or Abamectin",
        "dosage": "Neem oil 5 ml/L or Abamectin 0.5 ml/L of water",
        "spray_interval": "Repeat every 5–7 days",
        "tips": "Increase humidity, use water spray, introduce natural predators."
    },

    "Tomato_healthy": {
        "pesticides": ["No pesticides needed"],
        "recommended_product": "No pesticide required",
        "dosage": "-",
        "spray_interval": "-",
        "tips": "Your plant is healthy! Continue regular care and monitoring."
    }
}

# Preprocessing function
def preprocess(img):
    img = img.resize((224, 224))
    img = np.array(img)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(file).convert("RGB")
    processed = preprocess(img)

    preds = model.predict(processed)[0]
    idx = np.argmax(preds)

    prediction = class_names[idx]
    confidence = round(float(preds[idx] * 100), 2)

    # Fetch disease info safely
    info = disease_info.get(prediction, {})

    return render_template(
        "home.html",
        prediction=prediction,
        confidence=confidence,
        pesticides=info.get("pesticides", []),
        tips=info.get("tips", ""),
        recommended_product=info.get("recommended_product", ""),
        dosage=info.get("dosage", ""),
        spray_interval=info.get("spray_interval", "")
    )


if __name__ == "__main__":
    app.run(debug=True)

from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH    = "model/skin_model.h5"
UPLOAD_FOLDER = "static/uploads"
IMG_SIZE      = (64, 64)

CLASS_INFO = {
    "akiec": {
        "name":           "Actinic Keratoses",
        "description":    "A rough, scaly patch on the skin caused by years of sun exposure. Considered pre-cancerous if left untreated.",
        "severity":       "Medium",
        "severity_class": "medium",
        "remedies": [
            "Apply prescribed topical creams like fluorouracil or imiquimod",
            "Use SPF 50+ sunscreen every day without fail",
            "Cryotherapy (liquid nitrogen) is a common clinical treatment",
            "Avoid prolonged sun exposure especially between 10am–4pm",
            "Wear protective clothing and wide-brimmed hats outdoors",
            "Visit a dermatologist every 6 months for monitoring"
        ]
    },
    "bcc": {
        "name":           "Basal Cell Carcinoma",
        "description":    "The most common type of skin cancer. Grows slowly and rarely spreads, but must be treated promptly.",
        "severity":       "High",
        "severity_class": "high",
        "remedies": [
            "Seek immediate medical attention from a dermatologist",
            "Surgical excision is the most common and effective treatment",
            "Mohs surgery is used for difficult or recurring cases",
            "Radiation therapy may be used when surgery is not possible",
            "Apply prescribed topical treatments for superficial cases",
            "Regular follow-up every 3–6 months after treatment"
        ]
    },
    "bkl": {
        "name":           "Benign Keratosis",
        "description":    "A non-cancerous skin growth that appears waxy, scaly or slightly raised. Very common in older adults.",
        "severity":       "Low",
        "severity_class": "low",
        "remedies": [
            "No treatment needed — these are completely harmless",
            "Avoid scratching or picking at the growth",
            "Cryotherapy can be used for cosmetic removal",
            "Electrocautery or laser removal available at clinics",
            "See a doctor if the growth changes colour, shape or bleeds",
            "Monitor regularly for any unusual changes"
        ]
    },
    "df": {
        "name":           "Dermatofibroma",
        "description":    "A common benign skin nodule that usually appears on the legs. Often caused by a minor injury like an insect bite.",
        "severity":       "Low",
        "severity_class": "low",
        "remedies": [
            "No treatment is required as it is completely benign",
            "Surgical excision if it causes pain or cosmetic concern",
            "Avoid trauma or repeated injury to the area",
            "Cryotherapy can flatten the growth temporarily",
            "Consult a doctor if it grows rapidly or changes appearance",
            "Keep the area moisturised to avoid skin irritation"
        ]
    },
    "mel": {
        "name":           "Melanoma",
        "description":    "The most dangerous form of skin cancer. Develops in melanocytes. Early detection is critical for survival.",
        "severity":       "High",
        "severity_class": "high",
        "remedies": [
            "Seek emergency medical attention immediately",
            "Do not delay — early treatment significantly improves outcome",
            "Surgical excision is the primary treatment option",
            "Immunotherapy or targeted therapy for advanced stages",
            "Avoid all sun exposure and use SPF 50+ sunscreen daily",
            "Inform close family members as melanoma has genetic risk factors"
        ]
    },
    "nv": {
        "name":           "Melanocytic Nevi",
        "description":    "Common moles formed by clusters of pigmented cells. Usually harmless but should be monitored for changes.",
        "severity":       "Low",
        "severity_class": "low",
        "remedies": [
            "No treatment needed for normal moles",
            "Use ABCDE rule: Asymmetry, Border, Colour, Diameter, Evolving",
            "Apply sunscreen daily to prevent mole changes",
            "Avoid excessive sun exposure and tanning beds",
            "See a dermatologist if a mole changes shape, bleeds or itches",
            "Annual skin check recommended especially with many moles"
        ]
    },
    "vasc": {
        "name":           "Vascular Lesions",
        "description":    "Abnormalities of blood vessels including angiomas and pyogenic granulomas appearing on the skin surface.",
        "severity":       "Medium",
        "severity_class": "medium",
        "remedies": [
            "Consult a dermatologist to confirm the type of vascular lesion",
            "Pulsed dye laser is effective for most surface vascular lesions",
            "Avoid trauma or injury to the affected area",
            "Sclerotherapy can reduce size of deeper vascular growths",
            "Surgical removal for larger or problematic lesions",
            "Regular monitoring every 6–12 months is recommended"
        ]
    }
}

model = load_model(MODEL_PATH)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
print("✅ Model loaded successfully")

CLASS_KEYS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

def predict_image(img_path):
    img        = image.load_img(img_path, target_size=IMG_SIZE)
    arr        = image.img_to_array(img) / 255.0
    arr        = np.expand_dims(arr, axis=0)
    preds      = model.predict(arr)[0]
    idx        = int(np.argmax(preds))
    confidence = round(float(preds[idx]) * 100, 2)
    key        = CLASS_KEYS[idx]
    info       = CLASS_INFO[key]
    return {
        "name":           info["name"],
        "code":           key,
        "description":    info["description"],
        "severity":       info["severity"],
        "severity_class": info["severity_class"],
        "remedies":       info["remedies"],
        "confidence":     confidence,
        "all_scores": {
            CLASS_INFO[CLASS_KEYS[i]]["name"]: round(float(preds[i]) * 100, 2)
            for i in range(7)
        }
    }

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return render_template("index.html", error="No file uploaded")
    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", error="No file selected")
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    result = predict_image(filepath)
    return render_template("result.html", result=result, image_path=filepath)

if __name__ == "__main__":
    app.run(debug=True)
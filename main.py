from flask import Flask, render_template, request
from tensorflow.keras.models import load_model, Model
import numpy as np, cv2, os, joblib, matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

cnn_feature_extractor = load_model("cnn_feature_extractor.keras", compile=False)
xgb_ab = joblib.load("xgboost_abnormal.pkl")
xgb_poly = joblib.load("xgboost_polycystic.pkl")
le_ab = joblib.load("label_encoder_abnormal.pkl")
le_poly = joblib.load("label_encoder_polycystic.pkl")

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (128,128)) / 255.0
    return np.expand_dims(img, axis=0)

def diet_suggestion(poly_label_text):
    if "visible" in poly_label_text.lower() or "pcos" in poly_label_text.lower():
        return [
            "High-fiber vegetables (broccoli, spinach, beans)",
            "Lean proteins (fish, chicken, tofu)",
            "Low-GI carbs (brown rice, oats)",
            "Avoid sugary drinks and processed foods",
            "Exercise regularly and maintain hydration"
        ]
    return [
        "Balanced meals with fruits and vegetables",
        "Whole grains and lean proteins",
        "Plenty of water and physical activity",
        "Limit processed foods and sugars"
    ]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    img = preprocess_image(path)
    features = cnn_feature_extractor.predict(img)
    pred_ab = xgb_ab.predict(features)
    pred_poly = xgb_poly.predict(features)

    label_ab = le_ab.inverse_transform(pred_ab)[0]
    label_poly = le_poly.inverse_transform(pred_poly)[0]

    def predict_fn(images):
        feats = cnn_feature_extractor.predict(images)
        return np.column_stack((xgb_ab.predict_proba(feats)[:,0], xgb_ab.predict_proba(feats)[:,1]))

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        np.squeeze(img),
        predict_fn,
        top_labels=1,
        hide_color=0,
        num_samples=200
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=True,
        num_features=5,
        hide_rest=False
    )

    lime_path = os.path.join(app.config["UPLOAD_FOLDER"], "lime_" + file.filename)
    plt.imsave(lime_path, mark_boundaries(temp, mask))

    diet = diet_suggestion(label_poly)

    return render_template(
        "result.html",
        image_path=path,
        lime_path=lime_path,
        abnormality=label_ab,
        polycystic=label_poly,
        diet=diet
    )

if __name__ == "__main__":
    app.run(debug=False)

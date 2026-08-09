import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from xgboost import XGBClassifier
import joblib
import tensorflow as tf

print("\n=== STEP 0: STARTING PIPELINE ===\n")

print("STEP 1: Import check & tensorflow version")
print(" numpy:", np.__version__)
print(" pandas:", pd.__version__)
print(" tensorflow:", tf.__version__)
print(" xgboost loaded")

print("\nSTEP 2: Loading dataset CSV and preparing labels")
csv_path = "dataset/labels.csv"
img_dir = "dataset/images"
df = pd.read_csv(csv_path)
print(" Loaded CSV rows:", len(df))
print(" CSV head:")
print(df.head())

print("\nSTEP 3: Encoding labels")
le_abnormal = LabelEncoder()
le_poly = LabelEncoder()
df["abnormal_label"] = le_abnormal.fit_transform(
    df["Class label (whether the ultrasound images appears normal or has some abnormality)"]
)
df["poly_label"] = le_poly.fit_transform(
    df["Class label (whether polycsytic ovary is visible or not visible)"]
)
print(" Abnormal classes:", list(le_abnormal.classes_))
print(" Polycystic classes:", list(le_poly.classes_))

print("\nSTEP 4: Loading and preprocessing images")
IMG_SIZE = (128, 128)
def load_image(img_name):
    path = os.path.join(img_dir, img_name)
    img = cv2.imread(path)
    if img is None:
        print(" Warning: missing image:", img_name)
        return np.zeros((*IMG_SIZE, 3), dtype=np.float32)
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    return img

X = np.array([load_image(p) for p in df["imagePath"].values])
y_ab = np.array(df["abnormal_label"].values)
y_poly = np.array(df["poly_label"].values)
print(f" Images shape: {X.shape}")
print(" Label distribution (abnormal):", np.bincount(y_ab))
print(" Label distribution (poly):", np.bincount(y_poly))

print("\nSTEP 5: Train/test split")
X_train, X_test, y_ab_train, y_ab_test, y_poly_train, y_poly_test = train_test_split(
    X, y_ab, y_poly, test_size=0.2, random_state=42, stratify=y_ab
)
print(" Train samples:", len(X_train), " Test samples:", len(X_test))
print(" y_ab_train distribution:", np.bincount(y_ab_train))
print(" y_poly_train distribution:", np.bincount(y_poly_train))

print("\nSTEP 6: Building multi-task CNN (shared backbone, two binary heads)")
inp = Input(shape=(128,128,3))
x = Conv2D(32, (3,3), activation="relu")(inp)
x = MaxPooling2D((2,2))(x)
x = Conv2D(64, (3,3), activation="relu")(x)
x = MaxPooling2D((2,2))(x)
x = Conv2D(128, (3,3), activation="relu")(x)
x = MaxPooling2D((2,2))(x)
x = Flatten()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.3)(x)
feature_vector = Dense(128, activation="relu", name="feature_vector")(x)
ab_out = Dense(1, activation="sigmoid", name="ab_output")(feature_vector)
poly_out = Dense(1, activation="sigmoid", name="poly_output")(feature_vector)
multi_model = Model(inputs=inp, outputs=[ab_out, poly_out])
multi_model.compile(optimizer=Adam(learning_rate=1e-4),
                    loss={"ab_output":"binary_crossentropy","poly_output":"binary_crossentropy"},
                    metrics={"ab_output":"accuracy","poly_output":"accuracy"})
print(" Model summary:")
multi_model.summary(print_fn=lambda s: print(" ", s))

print("\nSTEP 7: Training CNN multi-task model")
history = multi_model.fit(
    X_train,
    {"ab_output": y_ab_train, "poly_output": y_poly_train},
    validation_data=(X_test, {"ab_output": y_ab_test, "poly_output": y_poly_test}),
    epochs=12,
    batch_size=32,
    verbose=1
)
print(" Training finished. Last epoch metrics:")
last = {k: v[-1] for k, v in history.history.items()}
print(last)

print("\nSTEP 8: Extracting feature vectors using the trained CNN")
feature_extractor = Model(inputs=multi_model.input, outputs=multi_model.get_layer("feature_vector").output)
X_train_features = feature_extractor.predict(X_train, batch_size=32, verbose=1)
X_test_features = feature_extractor.predict(X_test, batch_size=32, verbose=1)
print(" Feature shapes:", X_train_features.shape, X_test_features.shape)

print("\nSTEP 9: Training XGBoost classifiers on extracted features (Abnormality)")
xgb_ab = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, use_label_encoder=False, eval_metric="logloss")
xgb_ab.fit(X_train_features, y_ab_train)
y_ab_pred = xgb_ab.predict(X_test_features)
print(" Abnormality classification report:")
print(classification_report(y_ab_test, y_ab_pred))
print(" Abnormality accuracy:", accuracy_score(y_ab_test, y_ab_pred))

print("\nSTEP 10: Training XGBoost classifiers on extracted features (Polycystic)")
xgb_poly = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42, use_label_encoder=False, eval_metric="logloss")
xgb_poly.fit(X_train_features, y_poly_train)
y_poly_pred = xgb_poly.predict(X_test_features)
print(" Polycystic classification report:")
print(classification_report(y_poly_test, y_poly_pred))
print(" Polycystic accuracy:", accuracy_score(y_poly_test, y_poly_pred))

print("\nSTEP 11: Save models and encoders")
multi_model.save("cnn_multitask_model.keras")
feature_extractor.save("cnn_feature_extractor.keras")
joblib.dump(xgb_ab, "xgboost_abnormal.pkl")
joblib.dump(xgb_poly, "xgboost_polycystic.pkl")
joblib.dump(le_abnormal, "label_encoder_abnormal.pkl")
joblib.dump(le_poly, "label_encoder_polycystic.pkl")
print(" Saved files:")
print("  cnn_multitask_model.keras")
print("  cnn_feature_extractor.keras")
print("  xgboost_abnormal.pkl")
print("  xgboost_polycystic.pkl")
print("  label_encoder_abnormal.pkl")
print("  label_encoder_polycystic.pkl")

print("\nSTEP 12: Test single-sample prediction (end-to-end)")
def predict_image_endtoend(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (128,128)) / 255.0
    img = np.expand_dims(img, axis=0)
    feats = feature_extractor.predict(img)
    ab = xgb_ab.predict(feats)[0]
    poly = xgb_poly.predict(feats)[0]
    ab_label = le_abnormal.inverse_transform([ab])[0]
    poly_label = le_poly.inverse_transform([poly])[0]
    return ab_label, poly_label, xgb_ab.predict_proba(feats)[0], xgb_poly.predict_proba(feats)[0]

sample_img = os.path.join(img_dir, df["imagePath"].iloc[0])
ab_label, poly_label, ab_proba, poly_proba = predict_image_endtoend(sample_img)
print(" Sample image:", sample_img)
print("  Abnormality →", ab_label, " prob:", ab_proba)
print("  Polycystic →", poly_label, " prob:", poly_proba)

print("\nSTEP 13: Example diet recommendation logic")
def diet_suggestion(poly_label_text):
    if "visible" in poly_label_text.lower() or "pcos" in poly_label_text.lower():
        return ["High-fiber foods", "Lean proteins", "Low GI carbs", "Avoid sugary drinks", "Regular exercise"]
    return ["Balanced diet", "Fruits and vegetables", "Whole grains", "Stay hydrated"]

print(" Diet for sample:", diet_suggestion(poly_label))

print("\n=== PIPELINE COMPLETE ===\n")


import os
import logging
from pathlib import Path

import joblib
import pandas as pd
import pymysql

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# ------------------------------------------------
# 1. PROJECT PATH
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ------------------------------------------------
# 2. LOAD TRAINED MODEL FILES
# ------------------------------------------------

rf_model = joblib.load(
    MODEL_DIR / "random_forest_crop_model_6features.pkl"
)

outlier_detector = joblib.load(
    MODEL_DIR / "crop_outlier_detector_6features.pkl"
)

metadata = joblib.load(
    MODEL_DIR / "crop_metadata_6features.pkl"
)

FEATURES = metadata["features"]
FEATURE_RANGES = metadata["feature_ranges"]

logger.info("All six-feature model files loaded successfully!")


# ------------------------------------------------
# 3. CREATE FASTAPI APPLICATION
# ------------------------------------------------

app = FastAPI(
    title="Crop Recommendation API",
    description="Crop recommendation system for Agricultural Extension Officers",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ------------------------------------------------
# 4. DEFINE INPUT DATA
# ------------------------------------------------

class FarmerInput(BaseModel):
    N: float
    P: float
    K: float
    temperature: float
    humidity: float
    rainfall: float


# ------------------------------------------------
# 5. MYSQL / TIDB CLOUD CONNECTION
# ------------------------------------------------

def get_db_connection():

    required_variables = [
        "DB_HOST",
        "DB_USER",
        "DB_PASSWORD",
        "DB_NAME"
    ]

    missing_variables = [
        variable
        for variable in required_variables
        if not os.getenv(variable)
    ]

    if missing_variables:
        raise RuntimeError(
            f"Missing database environment variables: {missing_variables}"
        )

    return pymysql.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", "4000")),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"),

        charset="utf8mb4",

        connect_timeout=15,

        ssl_ca=os.getenv(
            "DB_SSL_CA",
            "/etc/ssl/certs/ca-certificates.crt"
        ),
        ssl_verify_cert=True,
        ssl_verify_identity=True,

        autocommit=False
    )


# ------------------------------------------------
# 6. SAVE PREDICTION TO CLOUD DATABASE
# ------------------------------------------------

def save_prediction(data, predicted_crop, probability):

    connection = None

    try:
        connection = get_db_connection()

        with connection.cursor() as cursor:

            query = """
                INSERT INTO predictions
                (
                    N,
                    P,
                    K,
                    temperature,
                    humidity,
                    rainfall,
                    predicted_crop,
                    model_probability
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """

            values = (
                data.N,
                data.P,
                data.K,
                data.temperature,
                data.humidity,
                data.rainfall,
                predicted_crop,
                probability
            )

            cursor.execute(query, values)

        connection.commit()

        logger.info("Prediction successfully saved to TiDB Cloud.")

    except Exception:
        if connection:
            connection.rollback()

        logger.exception("Failed to save prediction to TiDB Cloud.")

        raise

    finally:
        if connection:
            connection.close()


# ------------------------------------------------
# 7. HOME ROUTE
# ------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to the Crop Recommendation API!",
        "status": "API is running"
    }


# ------------------------------------------------
# 8. HEALTH CHECK
# ------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "Random Forest",
        "features": FEATURES
    }


# ------------------------------------------------
# 9. CROP PREDICTION
# ------------------------------------------------

@app.post("/predict")
def predict_crop(data: FarmerInput):

    # Arrange input features in training order

    input_data = pd.DataFrame(
        [[
            data.N,
            data.P,
            data.K,
            data.temperature,
            data.humidity,
            data.rainfall
        ]],
        columns=FEATURES
    )

    # Check training dataset ranges

    out_of_range_features = {}

    for feature in FEATURES:

        minimum = FEATURE_RANGES[feature]["min"]
        maximum = FEATURE_RANGES[feature]["max"]

        value = float(input_data.iloc[0][feature])

        if value < minimum or value > maximum:

            out_of_range_features[feature] = {
                "entered_value": value,
                "minimum": minimum,
                "maximum": maximum
            }

    # Predict crop

    predicted_crop = rf_model.predict(input_data)[0]

    # Calculate probabilities

    probabilities = rf_model.predict_proba(input_data)[0]

    model_probability = round(
        float(max(probabilities)) * 100, 2
    )

    # Get top three recommendations

    top_indices = probabilities.argsort()[-3:][::-1]

    top_3 = []

    for index in top_indices:

        top_3.append({
            "crop": str(rf_model.classes_[index]),
            "model_probability": round(
                float(probabilities[index]) * 100, 2
            )
        })

    # Detect unusual input combinations

    anomaly_result = outlier_detector.predict(input_data)[0]

    anomaly_detected = bool(anomaly_result == -1)

    # Prepare warnings

    warnings = []

    if out_of_range_features:

        warnings.append(
            "One or more values are outside the training dataset ranges."
        )

    if anomaly_detected:

        warnings.append(
            "The input combination appears unusual. Please verify the farm data."
        )

    # Save prediction to TiDB Cloud

    try:

        save_prediction(
            data,
            str(predicted_crop),
            model_probability
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Prediction was generated, but saving to MySQL failed. Please try again."
        )

    # Return prediction after successful database save

    return {
        "status": "success",
        "predicted_crop": str(predicted_crop),
        "model_probability": model_probability,
        "top_3_recommendations": top_3,
        "out_of_range_features": out_of_range_features,
        "anomaly_detected": anomaly_detected,
        "warnings": warnings
    }


# ------------------------------------------------
# 10. DASHBOARD ROUTE
# ------------------------------------------------

@app.get("/dashboard", include_in_schema=False)
def dashboard():

    return FileResponse(
        BASE_DIR / "index.html"
    )

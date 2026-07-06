from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

app = Flask(__name__)

CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "http://localhost:8080",
                "http://127.0.0.1:8080",
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:8082",
                "http://127.0.0.1:8082",
            ]
        }
    }
)

# ==========================
# Load Models
# ==========================

logistic_model = joblib.load("models/logistic_model.pkl")
random_forest_model = joblib.load("models/random_forest_model.pkl")
linear_model = joblib.load("models/linear_regression_model.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")

print("All models loaded successfully!")

# ==========================
# Retention Score
# ==========================

def compute_retention_score(churn_probability, clv):

    churn_component = float(churn_probability) * 70

    clv_component = min(float(clv), 300000) / 300000 * 30

    score = churn_component + clv_component

    print("Churn Probability:", churn_probability)
    print("Predicted CLV:", clv)
    print("Churn Component:", churn_component)
    print("CLV Component:", clv_component)
    print("Final Retention Score:", round(score))

    return int(max(0, min(100, round(score))))

# ==========================
# Normalize Input
# ==========================

def normalize_customer_input(data):

    gender_map = {
        "male": 0,
        "female": 1
    }

    contract_map = {
        "month-to-month": "Month-to-month",
        "month to month": "Month-to-month",
        "one year": "One year",
        "two year": "Two year"
    }

    internet_map = {
        "fiber optic": "Fiber optic",
        "dsl": "DSL",
        "no internet": "No",
        "no": "No"
    }

    payment_map = {
        "electronic check": "Electronic check",
        "mailed check": "Mailed check",
        "bank transfer (automatic)": "Bank transfer (automatic)",
        "credit card (automatic)": "Credit card (automatic)"
    }

    return pd.DataFrame([{
        "gender": gender_map.get(
            str(data["gender"]).lower(),
            data["gender"]
        ),
        "tenure": int(data["tenure"]),
        "Contract": contract_map.get(
            str(data["contract"]).lower(),
            data["contract"]
        ),
        "InternetService": internet_map.get(
            str(data["internet"]).lower(),
            data["internet"]
        ),
        "PaymentMethod": payment_map.get(
            str(data["paymentMethod"]).lower(),
            data["paymentMethod"]
        ),
        "MonthlyCharges": float(data["monthlyPayment"])
    }])

# ==========================
# Prediction API
# ==========================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    print("\n========================")
    print("Prediction Request")
    print("========================")
    print(data)

    customer = normalize_customer_input(data)

    customer_encoded = preprocessor.transform(customer)

    # Random Forest -> Churn Prediction
    churn_prediction = random_forest_model.predict(customer_encoded)[0]

    # Logistic Regression -> Churn Probability
    churn_probability = logistic_model.predict_proba(customer_encoded)[0][1]

    # Linear Regression -> CLV
    predicted_clv = linear_model.predict(customer_encoded)[0]

    yearly_payment = float(data["monthlyPayment"]) * 12

    total_charges = float(data["monthlyPayment"]) * float(data["tenure"])

    retention_score = compute_retention_score(
        churn_probability,
        predicted_clv
    )

    # Risk Level
    if churn_probability >= 0.65:
        risk_level = "High Risk"
    elif churn_probability >= 0.40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    # Recommendation
    if risk_level == "High Risk" and predicted_clv > 400000:
        recommendation = "Assign Premium Support"

    elif risk_level == "High Risk":
        recommendation = "Offer 20% Discount"

    elif risk_level == "Medium Risk":
        recommendation = "Upgrade Contract"

    else:
        recommendation = "Customer is Loyal"

    print(customer)
    print("Predicted CLV:", predicted_clv)
    print("Churn Probability:", churn_probability)
    print("Retention Score:", retention_score)

    return jsonify({

        "customerId": data["customerId"],
        "gender": data["gender"],
        "tenure": data["tenure"],
        "contract": data["contract"],
        "internet": data["internet"],
        "paymentMethod": data["paymentMethod"],
        "monthlyPayment": data["monthlyPayment"],

        "yearlyPayment": round(yearly_payment, 2),
        "totalCharges": round(total_charges, 2),

        "churn": bool(churn_prediction),

        "churnProbability": round(float(churn_probability), 4),

        "clv": round(float(predicted_clv), 2),

        "retentionScore": retention_score,

        "riskLevel": risk_level,

        "recommendation": recommendation,

        "createdAt": pd.Timestamp.now().isoformat()

    })

# ==========================
# Run Flask
# ==========================

if __name__ == "__main__":
    app.run(debug=True)
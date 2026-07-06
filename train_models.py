import joblib
import pandas as pd

# Load dataset
df = pd.read_csv("Churndataset/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Before Cleaning")
print(df.dtypes)

# Remove customerID (it's just an identifier)
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values with the median
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
# Create Customer Lifetime Value (CLV)
#df["CLV"] = df["MonthlyCharges"] * df["tenure"] * 12

#print("\nCreated CLV:")
#print(df[["MonthlyCharges", "tenure", "CLV"]].head())

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Create Customer Lifetime Value (CLV)
df["CLV"] = df["TotalCharges"] * 12

print("\nCreated CLV:")
print(df[["TotalCharges", "CLV"]].head())

print("\nAfter Cleaning")
print(df.dtypes)

print("\nMissing Values")
print(df.isnull().sum())
# Select features and target
X = df[
    [
        "gender",
        "tenure",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "MonthlyCharges"
    ]
]

#y = df["Churn"]

y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("\nSelected Features:")
print(X.head())

print("\nTarget:")
print(y.head())
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Convert Gender to numbers
X["gender"] = X["gender"].map({
    "Male": 0,
    "Female": 1
})

# Columns with more than two categories
categorical_features = [
    "Contract",
    "InternetService",
    "PaymentMethod"
]

# Apply One-Hot Encoding
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# Transform the data
X_encoded = preprocessor.fit_transform(X)
feature_columns = preprocessor.get_feature_names_out()
print("\nShape after Encoding:")
print(X_encoded.shape)
from sklearn.model_selection import train_test_split

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)
from sklearn.linear_model import LogisticRegression, LinearRegression

# Create Model
#logistic_model = LogisticRegression(random_state=42)
logistic_model = LogisticRegression(
    random_state=42,
    max_iter=1000
)
# Train Model
logistic_model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")
# Predict on Test Data
y_pred = logistic_model.predict(X_test)

print("\nPredictions:")
print(y_pred[:10])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("\nLogistic Regression Accuracy:")
print(accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Create Random Forest Model
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
random_forest_model.fit(X_train, y_train)

print("\nRandom Forest Model Trained Successfully!")
# Predict
rf_predictions = random_forest_model.predict(X_test)

print("\nRandom Forest Predictions:")
print(rf_predictions[:10])
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)
rf_cm = confusion_matrix(y_test, rf_predictions)

print("\nRandom Forest Confusion Matrix:")
print(rf_cm)
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_predictions))
print(df.columns)


X_clv = X_encoded
y_clv = df["CLV"]
from sklearn.model_selection import train_test_split

X_train_clv, X_test_clv, y_train_clv, y_test_clv = train_test_split(
    X_clv,
    y_clv,
    test_size=0.2,
    random_state=42
)
linear_model = LinearRegression()

linear_model.fit(X_train_clv, y_train_clv)

print("\nLinear Regression Model Trained Successfully!")
clv_predictions = linear_model.predict(X_test_clv)

print("\nFirst 10 CLV Predictions:")
print(clv_predictions[:10])
from sklearn.metrics import mean_absolute_error, r2_score
mae = mean_absolute_error(y_test_clv, clv_predictions)
r2 = r2_score(y_test_clv, clv_predictions)

print("\nMean Absolute Error:")
print(mae)

print("\nR2 Score:")
print(r2)
# ==========================
# SAVE MODELS
# ==========================

# ==========================
# SAVE MODELS
# ==========================

#import joblib

joblib.dump(logistic_model, "models/logistic_model.pkl")
joblib.dump(random_forest_model, "models/random_forest_model.pkl")
joblib.dump(linear_model, "models/linear_regression_model.pkl")

joblib.dump(preprocessor, "models/preprocessor.pkl")
joblib.dump(feature_columns, "models/feature_columns.pkl")

print("\nAll models saved successfully!")
print("Preprocessor saved successfully!")
print("Feature columns saved successfully!")
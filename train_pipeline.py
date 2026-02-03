import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# Load data
data = pd.read_csv(r"data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Drop customerID (not useful for ML)
data.drop("customerID", axis=1, inplace=True)

# Convert target variable
data["Churn"] = data["Churn"].map({"Yes": 1, "No": 0})

# Encode categorical columns
for col in data.select_dtypes(include=["object", "string"]).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Split features and target
X = data.drop("Churn", axis=1)
y = data["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- BASELINE MODEL ----------------
# ---------------- BASELINE MODEL ----------------
baseline_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
baseline_model.fit(X_train, y_train)

baseline_preds = baseline_model.predict(X_test)
baseline_f1 = f1_score(y_test, baseline_preds)

joblib.dump(baseline_model, "models/baseline_model.pkl")

# ---------------- NEW MODEL ----------------
new_model = RandomForestClassifier(n_estimators=100, random_state=42)
new_model.fit(X_train, y_train)
new_preds = new_model.predict(X_test)
new_f1 = f1_score(y_test, new_preds)

print(f"Baseline F1-score: {baseline_f1:.4f}")
print(f"New Model F1-score: {new_f1:.4f}")

# ---------------- CONDITIONAL GATE ----------------
# Deployment gate: prevents model regression in production
if new_f1 >= baseline_f1:
    joblib.dump(baseline_model, "models/production_model_v1.pkl")
    print("✅ New model approved for deployment")
else:
    print("❌ New model rejected")

with open("metrics.txt", "w") as f:
    f.write(f"Baseline F1-score: {baseline_f1}\n")
    f.write(f"New Model F1-score: {new_f1}\n")

import joblib
import pandas as pd

# =========================
# LOAD ARTIFACTS
# =========================

kmeans = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")

# =========================
# NEW CUSTOMER DATA
# =========================

new_customer = pd.DataFrame({
    "MonetaryValue": [500],
    "Frequency": [5],
    "Recency": [20]
})

# =========================
# SCALE DATA
# =========================

scaled_data = scaler.transform(new_customer)

# =========================
# PREDICT CLUSTER
# =========================

cluster = kmeans.predict(scaled_data)

print("Predicted Cluster:", cluster[0])
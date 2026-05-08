print("SCRIPT STARTED")
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# LOAD DATA
# =========================

df = pd.read_excel("data/online_retail_II.xlsx", sheet_name=0)

# =========================
# CLEANING
# =========================

cleaned_df = df.copy()

cleaned_df["Invoice"] = cleaned_df["Invoice"].astype("str")

# keep only valid invoices
mask = (
    cleaned_df["Invoice"].str.match("^\\d{6}$") == True
)

cleaned_df = cleaned_df[mask]

# stock code filtering
cleaned_df["StockCode"] = cleaned_df["StockCode"].astype("str")

mask = (
    (cleaned_df["StockCode"].str.match("^\\d{5}$") == True)
    | (cleaned_df["StockCode"].str.match("^\\d{5}[a-zA-Z]+$") == True)
    | (cleaned_df["StockCode"].str.match("^PADS$") == True)
)

cleaned_df = cleaned_df[mask]

# remove null customers
cleaned_df.dropna(subset=["Customer ID"], inplace=True)

# remove zero/negative price
cleaned_df = cleaned_df[cleaned_df["Price"] > 0.0]

# =========================
# FEATURE ENGINEERING
# =========================

cleaned_df["SalesLineTotal"] = (
    cleaned_df["Quantity"] * cleaned_df["Price"]
)

# aggregate customer features
aggregated_df = cleaned_df.groupby(
    by="Customer ID",
    as_index=False
).agg(
    MonetaryValue=("SalesLineTotal", "sum"),
    Frequency=("Invoice", "nunique"),
    LastInvoiceDate=("InvoiceDate", "max")
)

# recency
max_invoice_date = aggregated_df["LastInvoiceDate"].max()

aggregated_df["Recency"] = (
    max_invoice_date - aggregated_df["LastInvoiceDate"]
).dt.days

# =========================
# OUTLIER REMOVAL
# =========================

M_Q1 = aggregated_df["MonetaryValue"].quantile(0.25)
M_Q3 = aggregated_df["MonetaryValue"].quantile(0.75)
M_IQR = M_Q3 - M_Q1

monetary_outliers_df = aggregated_df[
    (
        aggregated_df["MonetaryValue"]
        > (M_Q3 + 1.5 * M_IQR)
    )
    |
    (
        aggregated_df["MonetaryValue"]
        < (M_Q1 - 1.5 * M_IQR)
    )
].copy()

F_Q1 = aggregated_df["Frequency"].quantile(0.25)
F_Q3 = aggregated_df["Frequency"].quantile(0.75)
F_IQR = F_Q3 - F_Q1

frequency_outliers_df = aggregated_df[
    (
        aggregated_df["Frequency"]
        > (F_Q3 + 1.5 * F_IQR)
    )
    |
    (
        aggregated_df["Frequency"]
        < (F_Q1 - 1.5 * F_IQR)
    )
].copy()

# keep non-outliers only
non_outliers_df = aggregated_df[
    (~aggregated_df.index.isin(monetary_outliers_df.index))
    &
    (~aggregated_df.index.isin(frequency_outliers_df.index))
]

# =========================
# SCALING
# =========================

scaler = StandardScaler()

scaled_data = scaler.fit_transform(
    non_outliers_df[
        ["MonetaryValue", "Frequency", "Recency"]
    ]
)

scaled_data_df = pd.DataFrame(
    scaled_data,
    columns=["MonetaryValue", "Frequency", "Recency"]
)

# =========================
# TRAIN KMEANS
# =========================

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    max_iter=1000
)

cluster_labels = kmeans.fit_predict(scaled_data_df)

non_outliers_df["Cluster"] = cluster_labels

# =========================
# SAVE ARTIFACTS
# =========================

joblib.dump(kmeans, "models/kmeans.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Training complete!")
print("Artifacts saved successfully!")
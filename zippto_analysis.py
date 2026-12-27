
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("All libraries imported successfully!")

# =====================================================
# 1. LOAD DATASET
# =====================================================

orders = pd.read_csv("orders.csv")

print("\nDataset loaded successfully!")
print("Original shape:", orders.shape)

print("\nFirst 5 rows:")
print(orders.head())

print("\nColumn names:")
print(orders.columns.tolist())


# =====================================================
# 2. INITIAL DATA QUALITY CHECK
# =====================================================

print("\n--- DATA TYPES ---")
print(orders.dtypes)

print("\n--- MISSING VALUES ---")
print(orders.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print("Duplicate rows:", orders.duplicated().sum())

print("\n--- DUPLICATE ORDER IDs ---")
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())

print("\n--- ORDER STATUS ---")
print(orders["status"].value_counts(dropna=False))

print("\n--- ORIGINAL CITY VALUES ---")
print(orders["city"].value_counts(dropna=False))

print("\n--- SOURCE SYSTEM ---")
print(orders["source_system"].value_counts(dropna=False))


# =====================================================
# 3. PRESERVE ORIGINAL TIMESTAMPS AND CONVERT TO UTC
# =====================================================

print("\n--- TIMESTAMP CONVERSION ---")

orders["created_at_original"] = orders["created_at"].copy()

app_mask = orders["source_system"].eq("app")
legacy_mask = orders["source_system"].eq("legacy_pos")

orders["created_at_utc"] = pd.Series(
    pd.NaT,
    index=orders.index,
    dtype="datetime64[ns, UTC]"
)

# APP timestamps are in IST.
app_time = pd.to_datetime(
    orders.loc[app_mask, "created_at_original"],
    format="mixed",
    errors="coerce"
)

app_time = (
    app_time.dt.tz_localize("Asia/Kolkata")
            .dt.tz_convert("UTC")
)

orders.loc[app_mask, "created_at_utc"] = app_time

# LEGACY POS timestamps are already in UTC.
legacy_time = pd.to_datetime(
    orders.loc[legacy_mask, "created_at_original"],
    format="mixed",
    errors="coerce",
    utc=True
)

orders.loc[legacy_mask, "created_at_utc"] = legacy_time

print("App timestamp rows:", app_mask.sum())
print("Legacy timestamp rows:", legacy_mask.sum())

print(
    "App missing timestamps:",
    orders.loc[app_mask, "created_at_utc"].isna().sum()
)

print(
    "Legacy missing timestamps:",
    orders.loc[legacy_mask, "created_at_utc"].isna().sum()
)

print(
    "Total missing UTC timestamps:",
    orders["created_at_utc"].isna().sum()
)

print("\nSample converted timestamps:")
print(
    orders[
        ["order_id", "source_system", "created_at_original", "created_at_utc"]
    ].head(10).to_string(index=False)
)


# =====================================================
# 4. DUPLICATE ORDER INVESTIGATION
# =====================================================

print("\n--- DUPLICATE ORDER INVESTIGATION ---")

duplicate_orders = orders[
    orders["order_id"].duplicated(keep=False)
].copy()

print("Total rows involved:", len(duplicate_orders))

print("\nFirst 20 duplicate records:")
print(
    duplicate_orders.sort_values("order_id")
    .head(20)
    .to_string(index=False)
)

print("\nRepeated order ID counts:")
print(
    duplicate_orders["order_id"]
    .value_counts()
    .head(10)
)

print("\n--- DUPLICATE GROUP SIZE ---")

duplicate_counts = duplicate_orders["order_id"].value_counts()

print(duplicate_counts.value_counts().sort_index())

print("\n--- SOURCE SYSTEM COMBINATION ---")

source_check = duplicate_orders.groupby("order_id")["source_system"].agg(
    lambda x: ", ".join(sorted(set(x)))
)

print(source_check.value_counts())


# =====================================================
# 5. APP AND LEGACY TIMESTAMP MATCHING
# =====================================================

print("\n--- TIMESTAMP CONSISTENCY CHECK ---")

app_data = duplicate_orders[
    duplicate_orders["source_system"].eq("app")
].copy()

legacy_data = duplicate_orders[
    duplicate_orders["source_system"].eq("legacy_pos")
].copy()

timestamp_check = app_data[
    ["order_id", "created_at_utc"]
].merge(
    legacy_data[["order_id", "created_at_utc"]],
    on="order_id",
    suffixes=("_app", "_legacy")
)

timestamp_check["timestamp_match"] = (
    timestamp_check["created_at_utc_app"]
    == timestamp_check["created_at_utc_legacy"]
)

print("Total app-legacy pairs:", len(timestamp_check))

print(
    "Matching timestamps:",
    timestamp_check["timestamp_match"].sum()
)

print(
    "Non-matching timestamps:",
    (~timestamp_check["timestamp_match"]).sum()
)


# =====================================================
# 6. CREATE CLEANING DATAFRAME
# =====================================================

print("\n--- STARTING DATA CLEANING ---")

orders_clean = orders.copy()

# Standardize city names.
orders_clean["city"] = (
    orders_clean["city"]
    .astype("string")
    .str.strip()
    .str.lower()
)

city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

orders_clean["city"] = (
    orders_clean["city"]
    .map(city_mapping)
    .fillna(orders_clean["city"])
)

print("\n--- CITY STANDARDIZATION ---")

print("Original unique cities:", orders["city"].nunique())
print("Cleaned unique cities:", orders_clean["city"].nunique())

print("\nCleaned city values:")
print(orders_clean["city"].value_counts(dropna=False))


# =====================================================
# 7. REMOVE EXACT DUPLICATE ROWS
# =====================================================

print("\n--- REMOVING EXACT DUPLICATE ROWS ---")

before = len(orders_clean)

orders_clean = orders_clean.drop_duplicates().copy()

after = len(orders_clean)

print("Rows before cleaning:", before)
print("Rows after cleaning:", after)
print("Exact duplicate rows removed:", before - after)

print(
    "Remaining exact duplicate rows:",
    orders_clean.duplicated().sum()
)

print(
    "Remaining duplicate order IDs:",
    orders_clean["order_id"].duplicated().sum()
)


# =====================================================
# 8. INVESTIGATE REMAINING DUPLICATE ORDER IDs
# =====================================================

print("\n--- REMAINING DUPLICATE ORDER INVESTIGATION ---")

remaining_duplicates = orders_clean[
    orders_clean["order_id"].duplicated(keep=False)
].copy()

print("Rows involved:", len(remaining_duplicates))

sample_ids = remaining_duplicates["order_id"].unique()[:5]

for order_id in sample_ids:
    print(f"\nOrder ID: {order_id}")

    print(
        remaining_duplicates[
            remaining_duplicates["order_id"] == order_id
        ].to_string(index=False)
    )


# =====================================================
# 9. DUPLICATE CONSISTENCY CHECK
# =====================================================

print("\n--- DUPLICATE CONSISTENCY CHECK ---")

duplicate_groups = orders_clean[
    orders_clean["order_id"].duplicated(keep=False)
].copy()

check_columns = [
    "customer_id",
    "store_id",
    "rider_id",
    "city",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promo_code",
    "promised_minutes",
    "delivered_minutes",
    "is_test",
    "created_at_utc"
]

consistency = duplicate_groups.groupby("order_id")[
    check_columns
].nunique(dropna=False)

inconsistent_orders = consistency[
    (consistency > 1).any(axis=1)
]

print("Duplicate order IDs:", len(consistency))
print("Inconsistent duplicate orders:", len(inconsistent_orders))

print("\nFirst inconsistent orders:")
print(inconsistent_orders.head(10))

if len(inconsistent_orders) > 0:
    raise ValueError(
        "Inconsistent duplicate orders found. "
        "Investigate them before removing duplicate order IDs."
    )


# =====================================================
# 10. REMOVE DUPLICATE ORDER IDs
# =====================================================

print("\n--- REMOVING DUPLICATE ORDER IDs ---")

before = len(orders_clean)

orders_clean = orders_clean.drop_duplicates(
    subset="order_id",
    keep="first"
).copy()

after = len(orders_clean)

print("Rows before removing duplicate IDs:", before)
print("Rows after removing duplicate IDs:", after)
print("Duplicate order IDs removed:", before - after)


# =====================================================
# 11. REMOVE TEST ORDERS
# =====================================================

print("\n--- REMOVING TEST ORDERS ---")

before = len(orders_clean)

is_not_test = (
    orders_clean["is_test"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["false", "0", "no"])
)

orders_clean = orders_clean[is_not_test].copy()

after = len(orders_clean)

print("Rows before:", before)
print("Rows after:", after)
print("Test orders removed:", before - after)


# =====================================================
# 12. KEEP DELIVERED ORDERS ONLY
# =====================================================

print("\n--- KEEPING DELIVERED ORDERS ONLY ---")

orders_clean["status"] = (
    orders_clean["status"]
    .astype("string")
    .str.strip()
    .str.upper()
)

before = len(orders_clean)

orders_clean = orders_clean[
    orders_clean["status"] == "DELIVERED"
].copy()

after = len(orders_clean)

print("Rows before:", before)
print("Rows after:", after)
print("Non-delivered orders removed:", before - after)


# =====================================================
# 13. CREATE IST TIMESTAMP FOR BUSINESS ANALYSIS
# =====================================================

print("\n--- CREATING IST TIMESTAMP ---")

orders_clean["created_at_ist"] = (
    orders_clean["created_at_utc"]
    .dt.tz_convert("Asia/Kolkata")
)

orders_clean["order_hour_ist"] = (
    orders_clean["created_at_ist"].dt.hour
)

orders_clean["order_date_ist"] = (
    orders_clean["created_at_ist"].dt.date
)

print("\nSample IST timestamps:")

print(
    orders_clean[
        [
            "order_id",
            "created_at_original",
            "created_at_utc",
            "created_at_ist",
            "order_hour_ist",
            "order_date_ist"
        ]
    ].head(10).to_string(index=False)
)

print(
    "\nMissing IST timestamps:",
    orders_clean["created_at_ist"].isna().sum()
)


# =====================================================
# 14. FINAL DATA VERIFICATION
# =====================================================

print("\n========================================")
print("          FINAL CLEAN DATA")
print("========================================")

print("Original dataset rows:", len(orders))
print("Final cleaned rows:", len(orders_clean))

print(
    "Unique order IDs:",
    orders_clean["order_id"].nunique()
)

print(
    "Duplicate order IDs:",
    orders_clean["order_id"].duplicated().sum()
)

print(
    "Remaining exact duplicate rows:",
    orders_clean.duplicated().sum()
)

print("\n--- FINAL CITY COUNTS ---")
print(orders_clean["city"].value_counts(dropna=False))

print("\n--- FINAL STATUS COUNTS ---")
print(orders_clean["status"].value_counts(dropna=False))

print("\n--- FINAL SOURCE SYSTEM COUNTS ---")
print(orders_clean["source_system"].value_counts(dropna=False))

print("\n--- FINAL MISSING VALUES ---")
print(orders_clean.isnull().sum())

print("\n--- FINAL TIMESTAMP CHECK ---")

print(
    "Missing UTC timestamps:",
    orders_clean["created_at_utc"].isna().sum()
)

print(
    "Missing IST timestamps:",
    orders_clean["created_at_ist"].isna().sum()
)

print("\nFinal dataset shape:", orders_clean.shape)

# SAVE FINAL CLEANED DATASET
orders_clean.to_csv(
    "zippto_cleaned_data.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
print("File: zippto_cleaned_data.csv")

print("\nDATA CLEANING COMPLETED!")

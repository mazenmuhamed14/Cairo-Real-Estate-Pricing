import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


DATA_PATH = Path(r"D:\0depi\HW\Case_Study\data\cairo_real_estate_dataset.csv")
data_dir = Path(r"D:\0depi\HW\Case_Study\data")
models_dir = Path(r"D:\0depi\HW\Case_Study\models")

data_dir.mkdir(parents=True, exist_ok=True)
models_dir.mkdir(parents=True, exist_ok=True)


df = pd.read_csv(DATA_PATH)
print(f"✅ Data loaded successfully: {df.shape} rows")


df = df.drop_duplicates(subset=["listing_id"])
df = df.dropna(subset=["price_egp", "area_sqm"])

num_cols = df.select_dtypes(include=[np.number]).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

cat_cols = df.select_dtypes(exclude=[np.number]).columns
df[cat_cols] = df[cat_cols].fillna("Unknown")

df["price_per_sqm"] = df["price_egp"] / df["area_sqm"]
df["is_luxury"] = df["finishing_type"].isin(["Super Lux", "Lux"]).astype(int)

yes_no_cols = ["has_balcony", "has_parking", "has_security", "has_amenities", "is_negotiable"]
for col in yes_no_cols:
    if col in df.columns:
        df[col] = df[col].map({"Yes": 1, "No": 0})

target = "price_egp"
X = df.drop(columns=[target])
y = df[target]

numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

train_df.to_csv(data_dir / "processed_train.csv", index=False)
test_df.to_csv(data_dir / "processed_test.csv", index=False)
joblib.dump(preprocessor, models_dir / "preprocessor.joblib")

print("✅ Data processing completed successfully!")
print(f"🔹 Train shape: {X_train.shape}, Test shape: {X_test.shape}")
print(f"💾 Saved preprocessor to {models_dir / 'preprocessor.joblib'}")

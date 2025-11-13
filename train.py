import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json

data_dir = Path(r"D:\0depi\HW\Case_Study\data")
models_dir = Path(r"D:\0depi\HW\Case_Study\models")
outputs_dir = Path(r"D:\0depi\HW\Case_Study\outputs")

models_dir.mkdir(parents=True, exist_ok=True)
outputs_dir.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(data_dir / "processed_train.csv")
test_df = pd.read_csv(data_dir / "processed_test.csv")
preprocessor = joblib.load(models_dir / "preprocessor.joblib")

print(f"✅ Data loaded successfully! Train: {train_df.shape}, Test: {test_df.shape}")

target = "price_egp"
X_train = train_df.drop(columns=[target])
y_train = train_df[target]
X_test = test_df.drop(columns=[target])
y_test = test_df[target]


X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)


models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_prep, y_train)
    preds = model.predict(X_test_prep)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    results[name] = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 3)
    }

    
    joblib.dump(model, models_dir / f"{name.replace(' ', '_').lower()}.joblib")

with open(outputs_dir / "results_summary.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n✅ Training complete! Results:")
for name, metrics in results.items():
    print(f"{name}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}, R²={metrics['R2']}")

print(f"\n💾 Models saved to: {models_dir}")
print(f"📊 Results saved to: {outputs_dir / 'results_summary.json'}")

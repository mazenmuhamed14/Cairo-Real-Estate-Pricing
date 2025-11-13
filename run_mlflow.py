import mlflow
import mlflow.sklearn
from pathlib import Path
import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
data_dir = Path(r"D:\0depi\HW\Case_Study\data")
models_dir = Path(r"D:\0depi\HW\Case_Study\models")

train_df = pd.read_csv(data_dir / "processed_train.csv")
test_df = pd.read_csv(data_dir / "processed_test.csv")
preprocessor = joblib.load(models_dir / "preprocessor.joblib")


# Prepare Data 
target = "price_egp"
X_train = train_df.drop(columns=[target])
y_train = train_df[target]
X_test = test_df.drop(columns=[target])
y_test = test_df[target]

X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)

#  Define Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=42)
}

# Start MLflow Experiment
mlflow.set_experiment("New Cairo Pricing")

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        print(f"🚀 Training {name}...")

        model.fit(X_train_prep, y_train)
        preds = model.predict(X_test_prep)

        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        r2 = r2_score(y_test, preds)

        # 🔹 Log metrics
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        # 🔹 Log parameters
        if hasattr(model, "n_estimators"):
            mlflow.log_param("n_estimators", model.n_estimators)

        # 🔹 Log the model
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"✅ {name} logged with MAE={mae:,.0f} | RMSE={rmse:,.0f} | R²={r2:.3f}")

print("\n🎯 All models logged successfully! Run `mlflow ui` to view results.")

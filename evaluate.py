import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

outputs_dir = Path(r"D:\0depi\HW\Case_Study\outputs")
results_path = outputs_dir / "results_summary.json"
plots_dir = outputs_dir / "plots"

plots_dir.mkdir(parents=True, exist_ok=True)

with open(results_path, "r") as f:
    results = json.load(f)

df = pd.DataFrame(results).T  # Convert dict to DataFrame
print("✅ Model performance summary:\n")
print(df)

best_model = df["MAE"].idxmin()
best_score = df.loc[best_model, "MAE"]

print("\n🏆 Best Model:", best_model)
print(f"MAE = {best_score:,.0f} EGP")

plt.figure(figsize=(8, 5))
df[["MAE", "RMSE"]].plot(kind="bar", figsize=(8, 5))
plt.title("Model Performance Comparison")
plt.ylabel("Error (EGP)")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(plots_dir / "model_comparison.png")
plt.show()

plt.figure(figsize=(6, 4))
df["R2"].plot(kind="bar", color="skyblue")
plt.title("R² Scores by Model")
plt.ylabel("R²")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(plots_dir / "r2_scores.png")
plt.show()

print(f"\n📊 Charts saved to: {plots_dir}")

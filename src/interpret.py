import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from pathlib import Path


#1.Paths

MODEL_BUNDLE = Path("models/best_model.pkl")
FEATURES_CSV = Path("data/processed/features_2024.csv")
FIG_DIR      = Path("reports/figures")
TABLE_DIR    = Path("reports/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

# 2. Load the trained model bundle

print("Loading best model bundle...")
with open(MODEL_BUNDLE, "rb") as f:
    bundle = pickle.load(f)

model      = bundle["model"]
model_name = bundle["model_name"]
features   = bundle["features"]
X_train    = bundle["X_train"]
X_test     = bundle["X_test"]

print(f"  Model: {model_name}")
print(f"  Features: {features}")

# 3. Build a SHAP explainer

print("\nComputing SHAP values on the test set...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, list):
    shap_values = shap_values[1]
elif shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

print(f"  SHAP values shape: {shap_values.shape}")

# 4. Figure 6 — Global feature importance (mean |SHAP|)

mean_abs_shap = np.abs(shap_values).mean(axis=0)
importance_df = (
    pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs_shap})
    .sort_values("mean_abs_shap", ascending=True)
)

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(importance_df["feature"], importance_df["mean_abs_shap"],
        color="steelblue", edgecolor="white")
ax.set_xlabel("Mean |SHAP value|")
ax.set_title(f"Global feature importance — {model_name}")
for i, v in enumerate(importance_df["mean_abs_shap"]):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9)
fig.savefig(FIG_DIR / "fig6_shap_importance.png")
plt.close(fig)
print("Saved fig6_shap_importance.png")

importance_df.sort_values("mean_abs_shap", ascending=False).to_csv(
    TABLE_DIR / "shap_importance.csv", index=False
)

#5. Figure 7 - Shap summary beeswarm

print("Producing SHAP beeswarm...")
shap.summary_plot(
    shap_values,
    X_test,
    feature_names=features,
    show=False,
    plot_size=(9, 5),
)
plt.title(f"SHAP summary — {model_name}", fontsize=12)
plt.savefig(FIG_DIR / "fig7_shap_beeswarm.png", bbox_inches="tight")
plt.close()
print("Saved fig7_shap_beeswarm.png")

# 6. Figure 8 - Local explanation for a specific German sub-sector


print("\nSearching for a German sub-sector in the test set...")
df_full = pd.read_csv(FEATURES_CSV)


df_de = df_full[df_full["country_code"] == "DE"][features + ["sector", "nace_code"]].copy()

local_idx = None
local_row = None
for _, de_row in df_de.iterrows():
    de_values = de_row[features].to_numpy(dtype=float)
    match = np.where(np.all(np.isclose(X_test, de_values), axis=1))[0]
    if len(match) > 0:
        local_idx = int(match[0])
        local_row = de_row
        break

if local_idx is None:
    print("  No German sub-sector found in the test split. "
          "Using the first test observation instead.")
    local_idx = 0
    title_tag = "Test observation 0"
else:
    title_tag = f"Germany — {local_row['nace_code']}"
    print(f"  Found: {title_tag}")

# Build a SHAP Explanation object for the chosen row
base_value = explainer.expected_value
if isinstance(base_value, (list, np.ndarray)) and np.ndim(base_value) > 0:
    base_value = np.asarray(base_value).flatten()
    base_value = base_value[1] if len(base_value) > 1 else base_value[0]

explanation = shap.Explanation(
    values        = shap_values[local_idx],
    base_values   = base_value,
    data          = X_test[local_idx],
    feature_names = features,
)

shap.plots.waterfall(explanation, show=False, max_display=6)
plt.title(f"Local SHAP explanation — {title_tag}", fontsize=11)
plt.savefig(FIG_DIR / "fig8_shap_local_germany.png", bbox_inches="tight")
plt.close()
print("Saved fig8_shap_local_germany.png")


# 7. Console summary for the report

print("\n=== SHAP feature importance ranking ===")
ranked = importance_df.sort_values("mean_abs_shap", ascending=False)
for _, row in ranked.iterrows():
    print(f"  {row['feature']:<24s}  mean|SHAP| = {row['mean_abs_shap']:.4f}")

print("\nDone")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
)


# 1. Configuration

INPUT_FILE  = Path("data/processed/features_2024.csv")
FIG_DIR     = Path("reports/figures")
TABLE_DIR   = Path("reports/tables")
MODEL_DIR   = Path("models")
for d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

#2.Load the featured-engineered data

print('Loading feature-engineered dataset...')
df = pd.read_csv(INPUT_FILE)
print(f'shape: {df.shape}')

FEATURES = ["dii_verylow_pct",
    "dii_low_pct",
    "dii_high_pct",
    "dii_veryhigh_pct",
    "ict_training_any_pct",
    "ict_specialists_pct",
]
TARGET = "high_adopter"

X = df[FEATURES].values
y = df[TARGET].values
print(f'Features: {len(FEATURES)}, Target Classes: {np.bincount(y)}')

#3. Train / test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)
print(f"\nTrain set: {len(X_train)} rows, "
      f"Test set: {len(X_test)} rows")

#4. Define the three models

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            l1_ratio = 0,
            solver = 'saga',
            max_iter=5000,
            random_state=RANDOM_STATE,
        )),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE,
    ),
}

#5. Cross-validated evaluation on the training set

cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("\n=== 5-fold cross-validation on training set ===")
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=cv_strategy, scoring="accuracy")
    cv_results[name] = scores
    print(f"  {name:<20s}  accuracy = {scores.mean():.3f} ± {scores.std():.3f}")

#6.Final fit on training set, evaluation on held-out test set

print("\n=== Held-out test set performance ===")
test_results = []
fitted_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    fitted_models[name] = model

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    row = {
        "Model":      name,
        "Accuracy":   accuracy_score(y_test, y_pred),
        "Precision":  precision_score(y_test, y_pred),
        "Recall":     recall_score(y_test, y_pred),
        "F1":         f1_score(y_test, y_pred),
        "ROC-AUC":    roc_auc_score(y_test, y_proba),
        "CV-mean":    cv_results[name].mean(),
        "CV-std":     cv_results[name].std(),
    }
    test_results.append(row)
    print(f"  {name:<20s}  acc={row['Accuracy']:.3f}  "
          f"prec={row['Precision']:.3f}  rec={row['Recall']:.3f}  "
          f"f1={row['F1']:.3f}  auc={row['ROC-AUC']:.3f}")

results_df = pd.DataFrame(test_results)

# 7. Save the results table

results_path = TABLE_DIR / "model_results.csv"
results_df.to_csv(results_path, index=False)
print(f"\nSaved results table to: {results_path}")

#8. Figure 4 — model comparison bar chart
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
plot_df = results_df.melt(
    id_vars="Model",
    value_vars=metric_cols,
    var_name="Metric",
    value_name="Score",
)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model",
            palette="Set2", ax=ax)
ax.set_ylim(0, 1.05)
ax.set_title("Test-set performance: model comparison")
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.legend(loc="lower right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

fig.savefig(FIG_DIR / "fig4_model_comparison.png")
plt.close(fig)
print("Saved fig4_model_comparison.png")

# 9. Pick the best model and produce its confusion matrix

best_model_name = results_df.loc[results_df["F1"].idxmax(), "Model"]
best_model = fitted_models[best_model_name]
print(f"\nBest model on F1: {best_model_name}")

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(5, 4))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low adopter", "High adopter"],
)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion matrix — {best_model_name}")
fig.savefig(FIG_DIR / "fig5_confusion_matrix.png")
plt.close(fig)
print("Saved fig5_confusion_matrix.png")

# 10. Persist the best model + the test data for the next stage

with open(MODEL_DIR / "best_model.pkl", "wb") as f:
    pickle.dump({
        "model_name": best_model_name,
        "model":      best_model,
        "features":   FEATURES,
        "X_train":    X_train,
        "X_test":     X_test,
        "y_train":    y_train,
        "y_test":     y_test,
    }, f)
print(f"Saved best model bundle to: {MODEL_DIR / 'best_model.pkl'}")

print("\nDone.")
import pandas as pd
from pathlib import Path

# 1. Paths

PROCESSED_DIR = Path("data/processed")
INPUT_FILE  = PROCESSED_DIR / "merged_2024.csv"
OUTPUT_FILE = PROCESSED_DIR / "features_2024.csv"

# 2. Load

print("Loading merged dataset...")
df = pd.read_csv(INPUT_FILE)
print(f"  Initial shape: {df.shape}")

# 3. Drop columns we will not use as features

drop_cols = [
    "ai_inhouse_pct",
    "ai_considered_pct",
    "ai_purposes_pct",
    "dii_basic_plus_pct",
    "ict_specialists_and_training_pct",
    "ict_training_nospec_pct",
    "ict_training_other_pct",
]
df = df.drop(columns=drop_cols)
print(f"  After column drops: {df.shape}")

# 4. Drop rows missing the target variable

df = df.dropna(subset=["ai_used_pct"])
print(f"  After dropping rows with missing target: {df.shape}")

# 5. Complete-case filter on feature columns

df = df.dropna()
print(f"  After complete-case filter: {df.shape}")

# 6. Create the binary classification target

median_adoption = df["ai_used_pct"].median()
df["high_adopter"] = (df["ai_used_pct"] > median_adoption).astype(int)

print(f"\n  Median AI adoption rate (threshold): {median_adoption:.2f}%")
print(f"  Class balance:")
print(df["high_adopter"].value_counts().rename({0: "low", 1: "high"}).to_string())

# 7. Save

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved feature-engineered dataset to: {OUTPUT_FILE}")
print(f"Final shape: {df.shape}")
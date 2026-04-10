import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Paths and style
INPUT_FILE = Path("data/processed/features_2024.csv")
FIG_DIR    = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

# 2. Load Data

df = pd.read_csv(INPUT_FILE)
print(f'Loaded {len(df)} rows, {df['country_code'].nunique()} countries, '
      f'{df['nace_code'].nunique()} sub-sectors')

feature_cols = [
    "dii_verylow_pct",
    "dii_low_pct",
    "dii_high_pct",
    "dii_veryhigh_pct",
    "ict_training_any_pct",
    "ict_specialists_pct",
]

# 3. Figure 1 - Distribution of AI adoption rate


fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(df["ai_used_pct"], bins=30, kde=True, ax=ax,
             color="steelblue", edgecolor="white")
median_val = df["ai_used_pct"].median()
ax.axvline(median_val, color="crimson", linestyle="--", linewidth=2,
           label=f"Median = {median_val:.1f}%")
ax.set_xlabel("AI adoption rate (% of enterprises)")
ax.set_ylabel("Number of country × sector observations")
ax.set_title("Distribution of AI adoption across EU manufacturing sub-sectors, 2024")
ax.legend()
fig.savefig(FIG_DIR / "fig1_target_distribution.png")
plt.close(fig)
print("Saved fig1_target_distribution.png")

#4. Figure 2 - Correlation heatmap

corr_cols = feature_cols + ["ai_used_pct"]
corr = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax,
)
ax.set_title("Feature correlations (EU manufacturing, 2024)")
fig.savefig(FIG_DIR / "fig2_correlation_heatmap.png")
plt.close(fig)
print("Saved fig2_correlation_heatmap.png")
print("\nCorrelations with target:")
print(corr["ai_used_pct"].drop("ai_used_pct").sort_values(ascending=False).to_string())

# 5. Figure 3 — Germany vs rest of EU by sub-sector

df_plot = df.copy()
df_plot["is_germany"] = df_plot["country_code"].eq("DE").map(
    {True: "Germany", False: "Other EU"}
)

# Order sectors by the median EU adoption rate 
sector_order = (
    df_plot.groupby("nace_code")["ai_used_pct"]
    .median()
    .sort_values(ascending=False)
    .index.tolist()
)

fig, ax = plt.subplots(figsize=(10, 7))
sns.stripplot(
    data=df_plot[df_plot["is_germany"] == "Other EU"],
    y="nace_code", x="ai_used_pct", order=sector_order,
    color="lightgrey", size=6, alpha=0.8, ax=ax, label="Other EU countries",
)
sns.stripplot(
    data=df_plot[df_plot["is_germany"] == "Germany"],
    y="nace_code", x="ai_used_pct", order=sector_order,
    color="crimson", size=12, marker="D", ax=ax, label="Germany",
)
ax.axvline(median_val, color="black", linestyle=":", linewidth=1,
           label=f"EU median ({median_val:.1f}%)")
ax.set_xlabel("AI adoption rate (% of enterprises)")
ax.set_ylabel("NACE manufacturing sub-sector")
ax.set_title("Germany vs. rest of EU — AI adoption by manufacturing sub-sector, 2024")

# Deduplicate legend entries 
handles, labels = ax.get_legend_handles_labels()
unique = dict(zip(labels, handles))
ax.legend(unique.values(), unique.keys(), loc="lower right")

fig.savefig(FIG_DIR / "fig3_germany_vs_eu.png")
plt.close(fig)
print("Saved fig3_germany_vs_eu.png")


# 6. Summary statistics for the report

print("\n=== Summary statistics ===")
print(f"Countries represented : {df['country_code'].nunique()}")
print(f"Sub-sectors represented: {df['nace_code'].nunique()}")
print(f"Total observations     : {len(df)}")
print(f"Median AI adoption     : {median_val:.2f}%")
print(f"Mean AI adoption       : {df['ai_used_pct'].mean():.2f}%")
print(f"Max AI adoption        : {df['ai_used_pct'].max():.2f}% "
      f"({df.loc[df['ai_used_pct'].idxmax(), 'country']}, "
      f"{df.loc[df['ai_used_pct'].idxmax(), 'nace_code']})")
print(f"Min AI adoption        : {df['ai_used_pct'].min():.2f}%")

# Germany-specific summary
de = df[df["country_code"] == "DE"]
print(f"\nGermany: {len(de)} sub-sectors, "
      f"mean AI adoption = {de['ai_used_pct'].mean():.2f}%, "
      f"median = {de['ai_used_pct'].median():.2f}%")
print(f"Germany high-adopter sectors: {de['high_adopter'].sum()} / {len(de)}")
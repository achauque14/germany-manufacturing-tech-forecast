import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 1. Configuration

EMISSIONS_FILE = Path("data/raw/emissions_raw.csv")
FEATURES_FILE  = Path("data/processed/features_2024.csv")
PROCESSED_DIR  = Path("data/processed")
FIG_DIR        = Path("reports/figures")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"]  = 100
plt.rcParams["savefig.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

EMISSIONS_YEAR = 2023

# 2. Sector mapping

SECTOR_MAP = {
    "C10-C12": "C10-C12",
    "C13-C15": "C13-C15",
    "C16":     "C16-C18",
    "C17":     "C16-C18",
    "C18":     "C16-C18",
    "C19":     "C19",
    "C20":     "C20",
    "C21":     "C21",
    "C22":     "C22_C23",
    "C23":     "C22_C23",
    "C24":     "C24_C25",
    "C25":     "C24_C25",
    "C26":     "C26",
    "C27":     "C27",
    "C28":     "C28",
    "C29":     "C29_C30",
    "C30":     "C29_C30",
    "C31_C32": "C31-C33",
    "C33":     "C31-C33",
}

# 3. Load and tidy the emissions file

print("Loading emissions data...")
emis = pd.read_csv(EMISSIONS_FILE)
emis = emis.rename(columns={
    "geo":         "country_code",
    "nace_r2":     "nace_fine",
    "TIME_PERIOD": "year",
    "OBS_VALUE":   "ghg_intensity",
})[["country_code", "nace_fine", "year", "ghg_intensity"]]

# Restrict to the year we will analyse
emis = emis[emis["year"] == EMISSIONS_YEAR]
emis = emis.dropna(subset=["ghg_intensity"])
print(f"  {len(emis)} rows for year {EMISSIONS_YEAR}")


# 4. Aggregate fine NACE codes up to the ICT-level grouping
# ---------------------------------------------------------------------------
emis["nace_code"] = emis["nace_fine"].map(SECTOR_MAP)
emis = emis.dropna(subset=["nace_code"])  # drop any unmapped fine codes

emis_agg = (
    emis.groupby(["country_code", "nace_code"], as_index=False)["ghg_intensity"]
        .mean()
)
print(f"  {len(emis_agg)} country×sector rows after aggregation")

# 5. Merge with the ICT-side features dataset

print("Merging with AI features dataset...")
features = pd.read_csv(FEATURES_FILE)

merged = features.merge(emis_agg, on=["country_code", "nace_code"], how="inner")
print(f"  Merged shape: {merged.shape}")
print(f"  Countries:    {merged['country_code'].nunique()}")
print(f"  Sub-sectors:  {merged['nace_code'].nunique()}")

merged.to_csv(PROCESSED_DIR / "green_merged.csv", index=False)

# 6. Quick statistical summary


print("\n=== GHG intensity by adoption class ===")
group_stats = merged.groupby("high_adopter")["ghg_intensity"].agg(["mean", "median", "count"])
group_stats.index = ["Low adopter", "High adopter"]
print(group_stats.round(2).to_string())

# Median ratio is the meaningful comparison given the right-skewed distribution
median_low  = merged[merged["high_adopter"] == 0]["ghg_intensity"].median()
median_high = merged[merged["high_adopter"] == 1]["ghg_intensity"].median()
print(f"\nMedian GHG intensity ratio (high/low): "
      f"{median_high / median_low:.2f}")
print(f"  → High adopters are {(1 - median_high / median_low) * 100:.0f}% "
      f"cleaner than low adopters at the median.")

# Spearman rank correlation is more appropriate for log-distributed data
spearman = merged[["ai_used_pct", "ghg_intensity"]].corr(method="spearman").iloc[0, 1]
print(f"Spearman rank correlation (more robust to outliers): {spearman:.3f}")

# Pearson correlation between AI adoption rate and GHG intensity
corr = merged[["ai_used_pct", "ghg_intensity"]].corr().iloc[0, 1]
print(f"\nPearson r (ai_used_pct, ghg_intensity): {corr:.3f}")


# 7. Figure 9 — AI adoption vs GHG intensity
fig, ax = plt.subplots(figsize=(10, 6.5))

# Background scatter for non-German observations, coloured by adoption class
non_de = merged[merged["country_code"] != "DE"]
sns.scatterplot(
    data=non_de,
    x="ai_used_pct", y="ghg_intensity",
    hue="high_adopter",
    palette={0: "#5E7CB7", 1: "#E07A5F"},
    alpha=0.6, s=55, edgecolor="white",
    ax=ax,
)

# Highlight Germany
de = merged[merged["country_code"] == "DE"]
ax.scatter(
    de["ai_used_pct"], de["ghg_intensity"],
    color="black", s=140, marker="D",
    edgecolor="gold", linewidth=2,
    label="Germany", zorder=10,
)

# Annotate Germany's points with sector codes
for _, r in de.iterrows():
    ax.annotate(
        r["nace_code"],
        (r["ai_used_pct"], r["ghg_intensity"]),
        xytext=(7, 5), textcoords="offset points",
        fontsize=8, fontweight="bold",
    )

# Logarithmic y-axis: GHG intensity spans 4 orders of magnitude
# (a few g per euro for electronics, several thousand for refining)
ax.set_yscale("log")
ax.set_xlabel("AI adoption rate (% of enterprises)")
ax.set_ylabel("Greenhouse gas intensity (g CO2-eq per euro value added, log scale)")
ax.set_title(
    "AI adoption vs greenhouse-gas intensity, EU manufacturing sub-sectors "
    f"({EMISSIONS_YEAR} emissions, 2024 AI data)"
)

# Legend cleanup
handles, labels = ax.get_legend_handles_labels()
label_map = {"0": "Low AI adopter", "1": "High AI adopter", "Germany": "Germany"}
new_labels = [label_map.get(lab, lab) for lab in labels]
ax.legend(handles, new_labels, loc="upper right")

fig.savefig(FIG_DIR / "fig9_ai_vs_emissions.png")
plt.close(fig)
print("\nSaved fig9_ai_vs_emissions.png")
print("Done.")
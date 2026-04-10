import pandas as pd
from pathlib import Path

#1. Configuration

RAW_DIR = Path('data/raw')
PROCESSED_DIR = Path('data/processed')
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

AI_FILE = RAW_DIR / 'ai_raw.csv'
DII_FILE = RAW_DIR / 'dii_raw.csv'
ICT_FILE = RAW_DIR / 'ict_raw.csv'

REFERENCE_YEAR = 2024

AGGREGATE_GEOS = ["EU27_2020", "EA"]

# 2. Helper: tidy a raw Eurostat CSV

def tidy_eurostat(df: pd.DataFrame) -> pd.DataFrame:
    column_map = {
        "geo":                                                                                                    "country_code",
        "Geopolitical entity (reporting)":                                                                        "country",
        "nace_r2":                                                                                                "nace_code",
        "Statistical classification of economic activities in the European Community (NACE Rev. 2)":             "sector",
        "TIME_PERIOD":                                                                                            "year",
        "indic_is":                                                                                               "indicator",
        "OBS_VALUE":                                                                                              "value",
    }
    return df[list(column_map.keys())].rename(columns=column_map)


# 3. Helper: pivot from long to wide

def pivot_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """
    Eurostat publishes data in 'long' form: one row per
    (country, sector, year, indicator). For modelling we need
    'wide' form: one row per (country, sector, year) with each
    indicator becoming its own column.
    """
    return (
        df.pivot_table(
            index=["country_code", "country", "nace_code", "sector", "year"],
            columns = 'indicator',
            values = 'value',
            aggfunc = 'first'
        )
        .reset_index()
    )

# 4. Load and tidy each dataset

print('Loading raw files...')
ai_df = tidy_eurostat(pd.read_csv(AI_FILE))
dii_df = tidy_eurostat(pd.read_csv(DII_FILE))
ict_df = tidy_eurostat(pd.read_csv(ICT_FILE))

# Drop EU/euro-area aggregates from each file
for df in (ai_df, dii_df, ict_df):
    df.drop(df[df["country_code"].isin(AGGREGATE_GEOS)].index, inplace=True)


#filter each to the reference year
ai_2024= ai_df[ai_df['year'] == REFERENCE_YEAR].copy()
dii_2024= dii_df[dii_df['year'] == REFERENCE_YEAR].copy()
ict_2024= ict_df[ict_df['year'] == REFERENCE_YEAR].copy()

print(f"  AI rows (2024):  {len(ai_2024):>5}")
print(f"  DII rows (2024): {len(dii_2024):>5}")
print(f"  ICT rows (2024): {len(ict_2024):>5}")

# 5. Pivot each to wide form and give indicators readable names
# AI indicators 
# E_AI_TANY   : enterprises using at least one AI technology  (<- our target)
# E_AI_P1ANY  : enterprises using AI for at least one business purpose
# E_AI_EC     : enterprises that ever considered using AI
# E_AI_ADOWN  : enterprises whose AI was developed by own employees
ai_wide = pivot_to_wide(ai_2024).rename(columns={
    "E_AI_TANY":  "ai_used_pct",
    "E_AI_P1ANY": "ai_purposes_pct",
    "E_AI_EC":    "ai_considered_pct",
    "E_AI_ADOWN": "ai_inhouse_pct",
})

# Digital Intensity Index 
# E_DI4_VLO  : very low   (0-3  of 12 points)
# E_DI4_LO   : low        (4-6  of 12 points)
# E_DI4_HI   : high       (7-9  of 12 points)
# E_DI4_VHI  : very high  (10-12 of 12 points)
# E_DI4_GELO : basic plus (>=4 points, the EU Digital Decade benchmark)
dii_wide = pivot_to_wide(dii_2024).rename(columns={
    "E_DI4_VLO":  "dii_verylow_pct",
    "E_DI4_LO":   "dii_low_pct",
    "E_DI4_HI":   "dii_high_pct",
    "E_DI4_VHI":  "dii_veryhigh_pct",
    "E_DI4_GELO": "dii_basic_plus_pct",
})

# ICT training indicators ---------------------------------------------------
# E_ITT2        : provided ICT training to personnel
# E_ITSPT2      : employed ICT specialists
# E_ITSP2_ITT2  : employed specialists AND provided training
# E_ITSP2X_ITT2 : did NOT employ specialists but provided training
# E_ITUST2      : provided training to other (non-specialist) persons employed
ict_wide = pivot_to_wide(ict_2024).rename(columns={
    "E_ITT2":        "ict_training_any_pct",
    "E_ITSPT2":      "ict_specialists_pct",
    "E_ITSP2_ITT2":  "ict_specialists_and_training_pct",
    "E_ITSP2X_ITT2": "ict_training_nospec_pct",
    "E_ITUST2":      "ict_training_other_pct",
})

# 6. Merge the three wide tables

merge_keys = ["country_code", "country", "nace_code", "sector", "year"]

merged = (
    ai_wide
    .merge(dii_wide, on=merge_keys, how="left")
    .merge(ict_wide, on=merge_keys, how="left")
)

print(f"\nMerged dataset shape: {merged.shape}")
print(f"Rows with target present:           {merged['ai_used_pct'].notna().sum()}")
print(f"Rows with AI + DII features:        "
      f"{(merged['ai_used_pct'].notna() & merged['dii_high_pct'].notna()).sum()}")
print(f"Rows with AI + DII + ICT features:  "
      f"{(merged['ai_used_pct'].notna() & merged['dii_high_pct'].notna() & merged['ict_training_any_pct'].notna()).sum()}")


# 7. Save the merged file

output_path = PROCESSED_DIR / "merged_2024.csv"
merged.to_csv(output_path, index=False)
print(f"\nSaved merged dataset to: {output_path}")
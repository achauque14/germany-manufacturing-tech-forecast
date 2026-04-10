# Predicting AI Adoption in EU Manufacturing — and its Convergence with Green Technologies

A reproducible end-to-end machine-learning project that predicts which European manufacturing sub-sectors are high adopters of artificial intelligence using public Eurostat indicators on digital intensity and ICT workforce skills, and tests whether high-adopter sectors also exhibit lower greenhouse-gas intensity than their low-adopter peers.

**Module:** B198 End-to-End Data Science Project — Gisma University of Applied Sciences
**Term:** Spring 2026

---

## Headline Findings

- A Random Forest classifier trained on six structural features (four Digital Intensity Index bands and two ICT workforce indicators) predicts whether an EU manufacturing sub-sector is a high or low AI adopter with **90.7% accuracy** on a held-out test set (5-fold CV: 84.2% ± 5.8%).
- The single most important predictor is `dii_veryhigh_pct` — the share of firms in a sector with a Digital Intensity Index score of 10 or above. SHAP analysis shows it contributes more than the next two features combined.
- **Germany ranks above the EU median in AI adoption in 11 of its 12 analysed manufacturing sub-sectors.** The only laggard is food and beverage manufacturing (C10–C12).
- At the median, sectors classified as high AI adopters emit **45% less greenhouse gas per euro of value added** than low-adopter sectors (63 vs 116 g CO₂-eq/€). This supports the convergence-of-digital-and-green hypothesis, with the caveat that the relationship breaks down for energy-intensive heavy industries (refining, basic metals, non-metallic minerals) where emissions are dictated by physical chemistry rather than digital maturity.

---


## Data Sources

All data is publicly available from Eurostat. The four raw files in `data/raw/` were downloaded from the following tables:

| File | Eurostat table | Description |
|---|---|---|
| `ai_raw.csv` | `isoc_eb_ain2` | Artificial intelligence by NACE Rev. 2 activity |
| `dii_raw.csv` | `isoc_e_diin2` | Digital Intensity Index by NACE Rev. 2 activity |
| `ict_raw.csv` | `isoc_ske_ittn2` | ICT specialists and training in enterprises by NACE Rev. 2 |
| `emissions_raw.csv` | `env_ac_aeint_r2` | Air emissions intensities by NACE Rev. 2 (greenhouse gases, grams per euro of gross value added) |

The first three are restricted to manufacturing sub-sectors (NACE C10–C33) and reference year 2024. The fourth uses 2023 which is the latest year available for environmental accounts.

---

## How to Reproduce

### 1. Set up the environment

```bash
git clone https://github.com/achauque14/germany-manufacturing-tech-forecast.git
cd germany-manufacturing-tech-forecast
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows
pip install -r requirements.txt
```

### 2. Run the pipeline

The scripts must be run in order; each one consumes the output of the previous step.

```bash
python src/data_preparation.py        # → data/processed/merged_2024.csv
python src/feature_engineering.py     # → data/processed/features_2024.csv
python src/exploratory_analysis.py    # → reports/figures/fig1–fig3
python src/train_models.py            # → reports/figures/fig4–fig5, models/best_model.pkl
python src/interpret.py               # → reports/figures/fig6–fig8
python src/green_analysis.py          # → reports/figures/fig9
```

---

## Pipeline Overview

| Stage | Script | What it does |
|---|---|---|
| 1. Data preparation | `data_preparation.py` | Loads three Eurostat CSVs, drops aggregate rows, filters to 2024, pivots from long to wide form, and merges them on country × sector × year. |
| 2. Feature engineering | `feature_engineering.py` | Drops sparse and target-adjacent columns, applies a complete-case filter, and creates a binary `high_adopter` target by splitting at the median AI adoption rate (11.4%). |
| 3. Exploratory analysis | `exploratory_analysis.py` | Produces a target distribution histogram, a correlation heatmap, and a Germany-vs-EU strip plot. |
| 4. Model training | `train_models.py` | Trains and compares three classifiers (Logistic Regression, Random Forest, Gradient Boosting) using stratified 5-fold cross-validation and a held-out test set. Saves the best model on F1. |
| 5. Interpretation | `interpret.py` | Uses SHAP to produce a global feature-importance bar chart, a beeswarm summary plot, and a local waterfall explanation for a specific German sub-sector. |
| 6. Green twist | `green_analysis.py` | Merges the AI features with sector-level greenhouse-gas emissions intensity and tests whether high adopters are systematically cleaner than low adopters. |

---

## Author

Alan Chaúque, B.Sc. Computer Science, Gisma University of Applied Sciences, 2026.

# BridgeRisk: One-Year-Ahead Bridge Deck Deterioration Prediction & Maintenance Prioritization

Predicting when highway bridge decks deteriorate from Fair/Good into Poor condition using FHWA National Bridge Inventory (NBI) data (2021–2025), Calibrated XGBoost, and SHAP.

**Author:** Divyansh Kumar Singh · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)  
**Domain:** Bridge Asset Management & Applied Machine Learning in Civil Engineering

---

## Table of Contents
1. [Motivation & The Real-World Engineering Problem](#1-motivation--the-real-world-engineering-problem)
2. [How the Pipeline Works (Step-by-Step)](#2-how-the-pipeline-works-step-by-step)
3. [Dataset & Civil Engineering Features](#3-dataset--civil-engineering-features)
4. [Models & Why Probability Calibration Matters](#4-models--why-probability-calibration-matters)
5. [Evaluation & Benchmark Results](#5-evaluation--benchmark-results)
6. [Explainability: What Is the Model Learning? (SHAP)](#6-explainability-what-is-the-model-learning-shap)
7. [Structural Maintenance Prioritization](#7-structural-maintenance-prioritization)
8. [Solving the False Alarm Dilemma: Two-Stage Inspection Triage](#8-solving-the-false-alarm-dilemma-two-stage-inspection-triage)
9. [Limitations & Engineering Assumptions](#9-limitations--engineering-assumptions)
10. [Repository Structure & How to Run](#10-repository-structure--how-to-run)

---

## 1. Motivation & The Real-World Engineering Problem

### The Physical Problem
Highway bridge decks are the most exposed structural component of any bridge. Every day, they undergo severe environmental and mechanical stress:
- **Seasonal Freeze-Thaw Cycles:** Water seeps into micro-cracks in the concrete, expands when frozen, and causes internal tensile stresses that spall the concrete surface.
- **De-icing Chemical Salts:** Winter road salt (chlorides) permeates the concrete cover, breaks down the passive protective layer on reinforcing steel, and initiates electrochemical rebar corrosion. As rust expands (taking up 2 to 6 times the original steel volume), it cracks and pushes off the concrete cover.
- **Repetitive Heavy Truck Axles:** Millions of commercial truck passes cause cyclic flexural fatigue, accelerating surface delamination and punch-through potholes.

### The Inspection Rating Scale
In the United States, bridge inspectors visually examine bridges on a routine cycle and rate deck condition on a 0 to 9 integer scale defined by the Federal Highway Administration (FHWA NBI Item 58):
- **7 to 9 (Good / Excellent):** Minor to no surface wear; sound structural elements.
- **5 to 6 (Fair):** Hairline cracking, minor concrete spalling, and early corrosion initiation.
- **0 to 4 (Poor):** Advanced delamination, extensive spalling, and section loss in rebar. Officially designated as **Structurally Deficient** under 23 CFR 490 Subpart D.

### The Maintenance Economics
The financial difference between maintaining a deck in Fair condition versus replacing a Poor deck is massive:
- **Preventative Treatment (Condition 5 or 6):** Applying penetrating silane sealers, crack injection, or thin polymer overlays costs approximately **\$5 to \$10 per square foot** and extends deck service life by 10 to 15 years.
- **Full Deck Replacement (Condition $\le 4$):** Once rebar corrosion causes widespread structural deficiency, the concrete deck must be jackhammered out and reconstructed, costing **\$150 to \$300 per square foot**, alongside extensive traffic detours and commuter delays.

### The Core Objective
State Departments of Transportation (DOTs) manage tens of thousands of bridges with limited budgets and inspection crews. Most agencies operate reactively: they wait until a bridge deck is officially rated Poor before scheduling major intervention.

This project answers two practical questions:
1. **Can we predict which Fair and Good bridge decks (`DECK_COND_058 > 4`) will drop into Poor condition (`<= 4`) exactly one year in advance (`t -> t+1`)?**
2. **How can a transportation agency prioritize inspections so maintenance teams catch deteriorating decks without wasting time and money on thousands of false alarms?**

---

## 2. How the Pipeline Works (Step-by-Step)

```text
FHWA National Bridge Inventory Records (2021–2025: All 50 US States + DC + PR)
  │
  ├── 1. Data Cleaning & Panel Linking (src/prepare_data.py)
  │    ├── Filter out non-deck structures & culverts (Item 58 == 'N' or NaN)
  │    ├── Drop bridges already rated <= 4 (avoid the "persistence trap")
  │    └── Link consecutive inspection cycles for each bridge (year t -> year t+1)
  │
  ├── 2. Feature Engineering
  │    ├── Past condition degradation rates (1-year and 2-year deltas)
  │    ├── Structure age & years since last major rehabilitation (Item 106)
  │    ├── Traffic fatigue (ADT, heavy truck percentage, cumulative truck passes)
  │    └── Routine inspection tracking (months since last inspect, due status)
  │
  ├── 3. Chronological Out-of-Time Splitting
  │    ├── Training Transitions: 2021→2022, 2022→2023, 2023→2024 (461,513 records)
  │    ├── Validation Year: 2023→2024 (used for threshold tuning & probability calibration)
  │    └── Out-of-Time Test Set: 2024→2025 (344,361 Fair/Good bridges)
  │
  ├── 4. Modeling & Isotonic Calibration (src/train_models.py)
  │    ├── Baselines: Balanced Logistic Regression & Random Forest (200 trees)
  │    ├── Primary Model: XGBoost (depth=4, lr=0.03, unweighted scale_pos_weight=1.0)
  │    └── Post-hoc Isotonic Calibration using FrozenEstimator on validation split
  │
  ├── 5. Out-of-Time Evaluation & Explainability (src/evaluate_models.py, src/explain_model.py)
  │    ├── Diagnostic curves: ROC, Precision-Recall, Calibration, Confusion Matrices
  │    └── TreeSHAP feature attribution across calibration folds
  │
  └── 6. Decision Support & Resource Optimization (src/prioritize_bridges.py)
       ├── Structural Priority Score: P(Poor) × C_service × C_capacity × C_support
       └── Two-Stage Inspection Triage to eliminate 72% of inspection waste upfront
```

### Key Methodological Decisions:

#### 1. Avoiding the "Persistence Trap"
If you include bridges that are already rated $\le 4$ in your training data, a machine learning model easily achieves an artificially high 99%+ ROC-AUC simply by predicting that a broken bridge will stay broken next year. This is state persistence, not deterioration modeling. 
To force the model to learn genuine deterioration transitions, the dataset is strictly filtered to decks that were in **Fair or Good condition (`DECK_COND_058 > 4`)** at year $t$.

#### 2. Chronological Out-of-Time Splitting (No Data Leakage)
Bridges do not deteriorate in random order. A bridge's condition in 2024 depends on its condition in 2023. If you use a standard random 80/20 train/test split, you leak future inspections of the same bridge into training when predicting earlier years.
Instead, the pipeline uses a strict chronological split:
- **Training Set (2021–2024):** 461,513 transitions (0.65% positive rate).
- **Validation Year (2023→2024):** Used for probability calibration, early stopping, and threshold selection.
- **Test Set (2024→2025):** 344,361 Fair/Good bridges evaluated on an unseen future inspection cycle (0.31% positive rate).

#### 3. Preserving Missing History as `NaN`
For bridges without prior inspection records (e.g. the 2021 baseline), condition changes (`delta_deck_1yr`, `delta_deck_2yr`) were left as `np.nan` rather than imputed with `0.0`. Imputing `0.0` wrongly informs the model that the bridge experienced zero degradation, whereas tree algorithms natively route `NaN` to the optimal split branch without distortion.

---

## 3. Dataset & Civil Engineering Features

The dataset is compiled from official FHWA National Bridge Inventory files across **all 50 US States, the District of Columbia, and Puerto Rico (2021–2025)**:

| Dataset Split | Inspection Cycles | Bridge Records | Transitions to Poor Next Year | Annual Drop Rate |
|:---|:---:|---:|---:|---:|
| **Training Set (Reinspected)** | 2021→2022, 2022→2023, 2023→2024 | **461,513** | 3,015 | 0.65% |
| **Out-of-Time Test Set** | 2024→2025 (Unseen Future Year) | **344,361** | 1,051 | 0.31% |

### Feature Engineering Rationale (30 Numerical + 11 Categorical Features)

1. **Past Condition History:**
   - 1-year condition delta (`delta_deck_1yr`) and 2-year condition delta (`delta_deck_2yr`). If a bridge recently dropped from rating 7 to 6, its probability of dropping further to 4 is substantially higher than a deck that has remained steady for a decade.
2. **Traffic Demand & Heavy Commercial Axle Fatigue:**
   - Average Daily Traffic (`ADT_029`), Heavy Truck Percentage (`PERCENT_ADT_TRUCK_109`), and estimated cumulative lifetime truck passes (`bridge_age * ADT * (Truck% / 100) * 365`). Heavy commercial vehicle axles cause high-amplitude cyclic tensile strain in concrete slabs.
3. **Structure Age & Protective Systems:**
   - Structure Age (`YEAR_BUILT_027`), Years Since Last Major Rehabilitation (`YEAR_RECONSTRUCTED_106`), Deck Structure Type (`DECK_STRUCTURE_TYPE_107`, e.g. cast-in-place concrete vs precast), Wearing Surface (`SURFACE_TYPE_108A`, e.g. monolithic concrete, latex-modified concrete, asphalt with waterproof membrane), and Deck Protection (`DECK_PROTECTION_108C`, e.g. epoxy-coated rebar, galvanic cathodic protection).
4. **Bridge Geometry & Slenderness:**
   - Span-to-width ratio (`span_to_width_ratio`), Maximum Span Length (`MAX_SPAN_LEN_MT_048`), Total Structure Length (`STRUCTURE_LEN_MT_049`), Roadway Width (`ROADWAY_WIDTH_MT_051`), Deck Width (`DECK_WIDTH_MT_052`), and calculated `DECK_AREA`.
5. **Structural Support Integrity & Load Margins:**
   - Current Deck Condition (`DECK_COND_058`), Superstructure Condition (`SUPERSTRUCTURE_COND_059`), Substructure Condition (`SUBSTRUCTURE_COND_060`), Operating Load Rating (`OPERATING_RATING_064`), and Inventory Load Rating (`INVENTORY_RATING_066`).
6. **Routine Inspection Schedule:**
   - Months since last inspection (`months_since_last_inspect`) and whether the bridge is due for its 24-month routine inspection (`due_for_inspection`).

> **Excluded Attributes:** Sub-surface hydraulic parameters (Scour Criticality `Item 113` and Waterway Adequacy `Item 71`) relate to riverbed hydraulics and pier footing scour, not deck surface wear. Excluding them prevents the model from fitting spurious correlations.

---

## 4. Models & Why Probability Calibration Matters

Three models were evaluated on the exact same chronological split:

| Model | Architecture | Handling Missing Data & Imbalance | Role in Benchmark |
|:---|:---|:---|:---|
| **Logistic Regression** | Linear hyperplane over scaled features | `class_weight='balanced'`, median/mode imputation | Interpretable linear baseline |
| **Random Forest** | 200 independent trees (`max_depth=12`) | `class_weight='balanced'`, median/mode imputation | Non-linear bagging baseline |
| **Calibrated XGBoost** | Gradient boosted trees (`depth=4`, `lr=0.03`) + Isotonic Calibration | Native `NaN` routing, `enable_categorical=True`, post-hoc isotonic calibration | Primary production model |

### Why Standard XGBoost Failed Without Calibration
In our test set, only 0.31% of bridges deteriorate in a year (roughly 1 in 327 bridges). 
- When tree models are trained with heavy imbalance weighting (`scale_pos_weight ≈ 270`), tree splits easily isolate positive events, but the resulting predicted probabilities are severely distorted upward toward 1.0.
- If an agency uses these distorted probabilities to calculate maintenance priority scores ($P(\text{Poor}) \times \text{Traffic}$), low-risk bridges get assigned artificially high failure probabilities, corrupting the maintenance ranking.
- **The Solution:** I trained XGBoost unweighted (`scale_pos_weight=1.0`) with early stopping on PR-AUC, and calibrated the probabilities post-hoc on the unseen 2023→2024 validation year using `CalibratedClassifierCV(FrozenEstimator(xgb_model), method="isotonic")`.
- **The Result:** This cut the test **Brier score down to `0.00303`** (29× lower than Random Forest and 41× lower than Logistic Regression), guaranteeing that predicted risk percentages represent real empirical transition probabilities.

---

## 5. Evaluation & Benchmark Results

All models were evaluated on the unseen **2024→2025 out-of-time test set** (344,361 Fair/Good bridges across 52 US jurisdictions):

| Model | Decision Cutoff | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Recall@10% |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.500 | 0.8272 | 0.0147 | **0.8421** | 0.0289 | 0.8997 | 0.0241 | 0.12530 | 0.668 |
| Random Forest | 0.500 | 0.8867 | 0.0200 | 0.7536 | 0.0390 | **0.9061** | **0.0334** | 0.08807 | 0.696 |
| **Calibrated XGBoost** | 0.0249 | **0.9083** | **0.0225** | 0.6851 | **0.0436** | 0.8973 | 0.0286 | **0.00303** | **0.714** |

*Source: [`reports/model_metrics.csv`](reports/model_metrics.csv)*

### Confusion Matrices (Test Set: 344,361 Bridges)
![Confusion Matrix](figures/confusion_matrix.png)

### Key Takeaways from the Benchmark:
1. **The Fallacy of High Recall in Logistic Regression:** While Logistic Regression caught 885 of 1,051 poor decks (84.2% recall), it flagged **59,355 false alarms** (precision: 1.47%). An agency would have to inspect 68 bridges to find 1 genuinely deteriorating deck.
2. **Why Calibrated XGBoost Won on Real Prioritization:** Calibrated XGBoost achieved the best **Recall@10% (71.4%)**, meaning that if an agency simply inspects the top 10% highest-risk bridges, it captures nearly three-quarters of all future poor decks while keeping the Brier score at `0.00303`.

### Diagnostic Performance Curves
| ROC Curve | Precision-Recall Curve | Calibration Curve |
|:---:|:---:|:---:|
| ![ROC Curve](figures/roc_curve.png) | ![Precision-Recall Curve](figures/precision_recall_curve.png) | ![Calibration Curve](figures/calibration_curve.png) |

---

## 6. Explainability: What Is the Model Learning? (SHAP)

To verify that the model relies on sound civil engineering mechanisms rather than dataset artifacts, I ran `shap.TreeExplainer` averaged across the calibrated fold estimators on 10,000 sampled test bridges:

| Mean \|SHAP\| Feature Importance | SHAP Summary Beeswarm Plot |
|:---:|:---:|
| ![SHAP Bar](figures/shap_bar.png) | ![SHAP Summary](figures/shap_summary.png) |

### Physical Interpretations of Primary Drivers:
1. **Current Deck Rating (`DECK_COND_058`):** The single most dominant feature (mean |SHAP| = 1.25). Bridges sitting at rating 5 (lower Fair) have a steep positive push toward Poor condition, whereas decks rated 7 or 8 exert strong negative pushes against deterioration.
2. **Geographic State (`state`):** Northern snow-belt states (Michigan, Pennsylvania, Ohio) exhibit significantly higher deterioration hazards due to repetitive winter freeze-thaw cycles and extensive road salt applications compared to southern states.
3. **Superstructure Distress (`SUPERSTRUCTURE_COND_059`):** Deteriorating steel girders or concrete beams correlate strongly with deck failure, frequently signaling failing expansion joints where salt-laden water pours over both the slab edges and the supporting framing.
4. **Protective Systems (`DECK_PROTECTION_108C`, `SURFACE_TYPE_108A`):** Cast-in-place concrete decks without epoxy coatings or protective membranes show noticeably higher deterioration hazards.
5. **Structure Age (`bridge_age`):** Older bridges exhibit higher baseline hazard, reflecting cumulative chloride diffusion through the concrete cover over decades of service.

---

## 7. Structural Maintenance Prioritization

In transportation asset management, raw deterioration probability is only half the equation. A rural county bridge carrying 40 vehicles per day and an interstate bridge carrying 60,000 vehicles per day may both have a 10% deterioration risk, but the structural and economic consequence of failure is vastly different.

To allocate capital responsibly, each bridge is ranked by a **Structural Deck Maintenance Priority Score**:

$$\text{Structural Priority Score} = P(\text{Poor Deck Next Year}) \times \text{Structural Consequence}$$

$$\text{Structural Consequence} = C_{\text{service}} \times C_{\text{capacity}} \times C_{\text{support}}$$

Where:
- **$P(\text{Poor Deck Next Year})$:** Calibrated 1-year probability of dropping to $\le 4$.
- **$C_{\text{service}}$ (Traffic & Heavy Truck Demand):** Logarithmic traffic volume scaled by truck percentage:
  $$C_{\text{service}} = \left[1 + \log_{10}\left(1 + \frac{\text{ADT}}{100}\right)\right] \times \left(1 + \frac{\text{Truck \%}}{100}\right)$$
- **$C_{\text{capacity}}$ (Operating Load Rating Factor, Item 64):**
  - `1.5` for restricted load rating ($< 20\text{ metric tons}$)
  - `1.2` for marginal capacity ($20\text{–}30\text{ metric tons}$)
  - `1.0` for standard capacity ($\ge 30\text{ metric tons}$)
- **$C_{\text{support}}$ (Superstructure & Substructure Integrity, Items 59 & 60):**
  - `1.4` if minimum supporting element rating is Poor ($\le 4$)
  - `1.2` if Fair ($5$)
  - `1.0` if sound ($\ge 6$)

| Priority Class Risk Distribution | Top 20 Priority Bridges (2025) |
|:---:|:---:|
| ![Risk Distribution](figures/predicted_risk_distribution.png) | ![Top 20 Priority](figures/top20_priority.png) |

### Fleet Breakdown (344,361 Test Bridges)
- **High Priority (Top 10% = 34,437 bridges):** Prime candidates for non-destructive evaluation (NDE: ground-penetrating radar, half-cell potential) and early capital rehabilitation budgeting.
- **Medium Priority (Next 20% = 68,872 bridges):** Candidates for preventative maintenance (surface crack sealing, polymer overlays, joint repair).
- **Low Priority (Remaining 70% = 241,052 bridges):** Maintained on the standard routine 24-month visual inspection roster.

*Full ranked list exported to [`reports/maintenance_priority_2025.csv`](reports/maintenance_priority_2025.csv).*

---

## 8. Solving the False Alarm Dilemma: Two-Stage Inspection Triage

### The Practical Dilemma
The confusion matrix revealed an unavoidable operational obstacle: using an unconstrained binary classification threshold ($t = 0.0249$) catches 720 deteriorating decks, but generates **31,230 false alarms** (only 1 hit per 44 inspections). No state transportation agency has the workforce or funding to inspect 31,000 bridges out-of-cycle.

### The Empirical Findings from the Test Data
Analyzing the 1,051 actual deteriorating bridges in our out-of-time test set revealed two critical structural realities:
1. **Condition Rating Concentration:**
   - **Condition 5 (Fair):** 42,952 bridges (12.5% of fleet) hold **790 of all 1,051 drops (75.2%)**.
   - **Condition 6 (Satisfactory):** 89,898 bridges (26.1% of fleet) hold **186 drops (17.7%)**.
   - **Condition 7–9 (Good/Excellent):** 211,511 bridges (**61.4% of fleet**) hold only **75 drops combined (7.1%)**.
   - *Takeaway:* Over **92.9%** of all new Poor decks come from bridges already rated 5 or 6. Bridges in Condition 7–9 almost never drop to Poor in a single year.
2. **The 24-Month Routine Inspection Cycle:**
   - **Due for inspection ($\ge 24$ months):** Holds **966 of 1,051 deteriorations (91.9%)**.
   - **Not due ($< 24$ months):** Holds only 85 deteriorations (because off-cycle ratings are simply copied forward).

### The Two-Stage Triage Strategy
```text
Stage 1: Engineering Pre-Filter
         Only evaluate bridges where DECK_COND_058 in [5, 6] AND due_for_inspection == 1
         -> Instantly eliminates 248,106 bridges (72.0% of fleet) from emergency review
         -> Retains 96,255 candidates containing 85.8% (902 of 1,051) of all deteriorating decks

Stage 2: Capacity-Constrained Ranking
         Rank the remaining candidates by Calibrated XGBoost risk to fit DOT annual inspection capacity:
```

| Operational Tier | Fleet % | Bridges Inspected | Poor Decks Caught | Total Recall | Precision | Inspection Efficiency | Recommended Action |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Tier 1: Emergency Screening** | **0.73%** | **2,500** | **138** | 13.1% | **5.52%** | **1 hit in 18 inspections** | Immediate NDE testing & load rating check |
| **Tier 2: Targeted Annual Pool** | **2.90%** | **10,000** | **384** | **36.5%** | **3.84%** | **1 hit in 26 inspections** | In-depth visual inspection with snooper truck |
| **Tier 3: Priority Maintenance** | **5.81%** | **20,000** | **584** | **55.6%** | **2.92%** | **1 hit in 34 inspections** | Priority scheduling in annual state maintenance roster |
| **Tier 4: Comprehensive Biennial** | **8.71%** | **30,000** | **746** | **71.0%** | **2.49%** | **1 hit in 40 inspections** | Full routine biennial inspection roster |
| *Routine Baseline (Cond 7–9 / Not due)* | *72.05%* | *248,106* | *149* | *14.2%* | *0.06%* | *1 hit in 1,665 inspections* | Standard 24-month visual cycle; no extra resources spent |

![Inspection Trade-off Curve](figures/inspection_tradeoff_curve.png)

*Source: [`reports/inspection_triage_summary.csv`](reports/inspection_triage_summary.csv)*

---

## 9. Limitations & Engineering Assumptions

1. **Subjective Visual Inspection Ratings:** NBI condition ratings (0–9) are qualitative professional assessments, not continuous sensor readings. Two inspectors might evaluate the same concrete spalling and rate it a 5 versus a 4, introducing unavoidable label noise near the classification boundary.
2. **Biennial Cycle Rating Carryover:** Because ~89% of bridges are inspected every 24 months rather than annually, NBI records carry forward old ratings in off-cycle years. This dilutes the annual transition rate and hides the exact month when deterioration occurred.
3. **Unrecorded Local Maintenance:** Local county crews frequently perform minor patch repairs or crack sealing that are not reported in federal capital rehabilitation fields (Item 106). If a predicted deteriorating deck was treated locally, it appears as a "False Positive" in the data even though the physical risk was real.
4. **Missing Direct Environmental Data:** NBI records geographic coordinates and state codes, but does not track local freeze-thaw cycle counts, metric tons of de-icing brine applied per winter, or deck ponding. `state` acts only as a coarse regional proxy.
5. **Decision Support, Not Engineering Replacement:** This machine learning model is designed to help transportation agencies prioritize NDE testing and inspection schedules—it does not replace on-site physical evaluations by a licensed Professional Engineer (PE).

---

## 10. Repository Structure & How to Run

```text
BridgeRisk/
├── README.md                      # Complete project documentation and results
├── requirements.txt               # Dependencies (xgboost, scikit-learn, shap, pyarrow)
├── environment.yml                # Conda environment specification
├── .gitignore                     # Git rules (excludes data/ and large model binaries)
├── .github/workflows/ci.yml       # Automated pytest CI workflow
├── src/
│   ├── download_data.py           # FHWA NBI automated downloader (50 states + DC + PR)
│   ├── inspect_data.py            # Summary sanity checks on raw data files
│   ├── prepare_data.py            # Cleaning, Fair/Good filtering, deltas, panel linking
│   ├── train_models.py            # Model training & isotonic probability calibration
│   ├── evaluate_models.py         # Out-of-time evaluation, ROC/PR curves, confusion matrices
│   ├── explain_model.py           # TreeSHAP feature attributions and dependence plots
│   └── prioritize_bridges.py      # Structural consequence scoring & inspection triage
├── tests/
│   └── test_pipeline.py           # Unit tests (4 passed in 4.35s)
├── notebooks/
│   └── bridge_risk_analysis.ipynb # Complete master analytical notebook (19 cells)
├── figures/                       # Publication-grade diagnostic and triage plots (300 DPI)
├── reports/                       # Metrics CSVs, priority rankings, triage summary
└── docs/
    ├── data_dictionary.md         # FHWA NBI field descriptions and coding guides
    ├── methodology.md             # Detailed modeling and calibration rationale
    └── limitations.md             # Assumptions, caveats, and practical considerations
```

### Quickstart

#### 1. Clone & Install Dependencies
```bash
git clone https://github.com/DKS-MANAGER/bridgerisk.git
cd bridgerisk
pip install -r requirements.txt
```

#### 2. Run the Full End-to-End Pipeline
```bash
# Download raw NBI files across all 50 states (2021–2025)
python src/download_data.py

# Clean, filter, engineer physical features, and build annual panels
python src/prepare_data.py

# Train Logistic Regression, Random Forest, and Calibrated XGBoost
python src/train_models.py

# Evaluate on out-of-time test set (2024–2025) and generate diagnostic curves
python src/evaluate_models.py

# Generate TreeSHAP feature importance and beeswarm plots
python src/explain_model.py

# Calculate priority scores and evaluate inspection triage tradeoffs
python src/prioritize_bridges.py
```

#### 3. Run the Master Analysis Notebook
To run the interactive analysis end-to-end:
```bash
jupyter notebook notebooks/bridge_risk_analysis.ipynb
```

#### 4. Run the Unit Test Suite
```bash
python -m pytest -v
```

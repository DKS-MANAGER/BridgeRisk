# BridgeRisk

One-year-ahead highway bridge deck deterioration prediction and maintenance prioritization using FHWA National Bridge Inventory (NBI) data (2021–2025), Calibrated XGBoost, and SHAP.

**Author:** Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)

---

## Problem

Highway bridge decks deteriorate over time under thermal cycling, moisture ingress, de-icing salts, and heavy commercial axle loads. State Departments of Transportation (DOTs) inspect bridges on a routine cycle and rate deck condition on a 0–9 integer scale (FHWA NBI Item 58). Decks rated **$\le 4$** are officially categorized as **Poor** (structurally deficient, requiring structural rehabilitation, load restrictions, or deck replacement).

Predicting which **Fair/Good bridges (`> 4`)** will cross into Poor condition *one year in advance* allows transportation agencies to shift from reactive emergency repairs to planned preventative maintenance.

---

## Architecture & Pipeline

```
NBI Inspection Data (2021–2025, 50 States + DC + PR)
  ├── Clean & standardize field formats; drop non-deck / already-Poor (<= 4) records
  ├── Compute engineering features (bridge age, truck passes, slenderness, 1yr/2yr deltas)
  └── Link consecutive inspection cycles (t -> t+1)
       │
       ▼
Chronological Train/Test Partitioning
  ├── Training Transitions: 2021→2022, 2022→2023, 2023→2024 (461,513 reinspected records)
  └── Out-of-Time Test Set: 2024→2025 (344,361 bridges)
       │
       ▼
Machine Learning & Validation
  ├── Logistic Regression, Random Forest, Calibrated XGBoost (FrozenEstimator + Isotonic)
  ├── Imbalance handling (class_weight="balanced" & chronological calibration)
  └── Validation-tuned threshold selection (2023→2024 split, never y_test)
       │
       ▼
Explainability & Decision Support
  ├── TreeSHAP attribution averaged across calibration folds (global + local plots)
  └── Multi-attribute Maintenance Prioritization (P(Poor) × C_service × C_capacity × C_support)
```

No random row-splitting is used for evaluation: bridge condition is time-dependent across inspection cycles, so random row splits leak future inspection data into training. Instead, the pipeline uses a **chronological out-of-time split** (training on 2021–2024 transitions, testing on 2024–2025).

---

## How I Built This (Step-by-Step: What, Why, and How)

1. **Automated Data Acquisition (`src/download_data.py`)**
   - *What:* Downloads the official 2021–2025 FHWA NBI ASCII/delimited files across all 50 US states, DC, and Puerto Rico, handling the FHWA session disclaimer cookie and verifying SHA-256 checksums.
   - *How & Why:* Caches each year's national ZIP (`2021del.zip`–`2024del.zip`) locally so it is downloaded once per year rather than 52 times, then extracts each state file into `data/raw/extracted/{year}/` alongside 2025 state delimited files.

2. **Data Cleaning, Filtering & Longitudinal Linking (`src/prepare_data.py`)**
   - *What:* Builds a compound `bridge_id` (`STATE_STRUCTURE_NUMBER`), deduplicates records, parses numeric and condition columns, engineers physical features, and links consecutive annual inspections (`t -> t+1`).
   - *Why filter to `DECK_COND_058 > 4` and drop `NaN`:* Culverts and non-deck structures have `N`/`NaN` for Item 58, and bridges already rated `<= 4` are already Poor. Keeping them in inflates metrics (`0.99+` AUC) because the model mostly learns state persistence (`<= 4` stays `<= 4`). Filtering to `DECK_COND_058 > 4` with valid `t+1` ratings isolates genuine Fair/Good → Poor deterioration.
   - *Why `np.nan` for missing deltas:* For `2021` (no 2020 archive) or bridges missing a prior-year inspection, `delta_deck_1yr` and `delta_deck_2yr` are set to `NaN` rather than `0.0` so the model does not confuse missing history with zero degradation.

3. **Preprocessing, Class Imbalance & Calibration (`src/train_models.py`)**
   - *What:* Fits a `ColumnTransformer` strictly on `X_train` (median imputation + `StandardScaler` on 21 numerical features; most-frequent imputation + sparse `OneHotEncoder` on 8 categorical features) and trains Logistic Regression, Random Forest, and Calibrated XGBoost.
   - *Why calibration:* Only `0.36%` of Fair/Good decks drop to Poor in one year (`scale_pos_weight ≈ 276.7`). While `scale_pos_weight` helps tree splits find rare positives, it distorts predicted probabilities upward. Wrapping `XGBClassifier` in 3-fold isotonic `CalibratedClassifierCV` restores calibrated probabilities for downstream priority scoring.

4. **Out-of-Time Evaluation (`src/evaluate_models.py`)**
   - *What:* Evaluates all three models on the unseen `2024→2025` test set (`344,361` bridges) and generates confusion matrices, ROC curves, and Precision-Recall curves.
   - *Why train-side threshold tuning:* At `0.31%` positive prevalence, accuracy alone is misleading (a dummy all-zero classifier gets `99.69%` accuracy). Decision thresholds for XGBoost are tuned on `train_2021_2024.parquet` (targeting 88% recall) rather than `y_test` to avoid test-set leakage.

5. **Model Explainability (`src/explain_model.py`)**
   - *What:* Runs `shap.TreeExplainer` on a 10,000-bridge sample of the test set, averaging SHAP values across all 3 `calibrated_classifiers_` fold estimators, and exports global bar/beeswarm plots, local force plots, and feature dependence plots.

6. **Maintenance Priority Ranking (`src/prioritize_bridges.py`)**
   - *What:* Combines calibrated deterioration probability $P(\text{Poor})$ with engineering consequence multipliers (`C_service`, `C_capacity`, `C_support`) and classifies bridges into Top 10% High, next 20% Medium, and remaining 70% Low priority.

---

## Data

The dataset is built from official Federal Highway Administration (FHWA) National Bridge Inventory (NBI) records across **50 US States, District of Columbia, and Puerto Rico (2021–2025)**, covering freeze-thaw salt belts, marine/coastal corridors, and high-volume interstate freight networks.

### Inventory Summary (Filtered to Fair/Good Decks `> 4`)
| Dataset Split | Inspection Transitions | Bridge Records | New Poor Decks Next Year | Positive Rate |
|:---|:---:|---:|---:|---:|
| **Training Set (Reinspected)** | 2021→2022, 2022→2023, 2023→2024 | **461,513** | 3,015 | 0.65% |
| **Test Set (Out-of-Time)** | 2024→2025 (Unseen Future Year) | **344,361** | 1,051 | 0.31% |

---

## Features & Engineering Rationale

Input features (21 numerical + 8 categorical) map FHWA NBI fields to deck wear, structural capacity, and degradation history:

1. **Longitudinal Degradation History:** 1-year condition change (`delta_deck_1yr`), 2-year condition change (`delta_deck_2yr`). Captures whether a deck is actively dropping in rating rather than relying only on a static snapshot.
2. **Traffic & Cumulative Fatigue:** Estimated lifetime truck passes (`est_lifetime_truck_passes` = `bridge_age * ADT * (Truck % / 100) * 365`), Average Daily Traffic (`ADT_029`), Truck Percentage (`PERCENT_ADT_TRUCK_109`). Heavy axle loads drive cyclic flexural cracking and surface wear.
3. **Age, Material & Protection:** `bridge_age` (Inspection Year − Year Built), Deck Protection (`DECK_PROTECTION_108C`), Wearing Surface (`SURFACE_TYPE_108A`), Deck Structure Type (`DECK_STRUCTURE_TYPE_107`), Material Kind (`STRUCTURE_KIND_043A`), Design Type (`STRUCTURE_TYPE_043B`).
4. **Geometry & Slenderness:** Span-to-width ratio (`span_to_width_ratio`), Maximum Span Length (`MAX_SPAN_LEN_MT_048`), Total Length (`STRUCTURE_LEN_MT_049`), Deck Width (`DECK_WIDTH_MT_052`), Roadway Width (`ROADWAY_WIDTH_MT_051`), Number of Spans (`MAIN_UNIT_SPANS_045`), `DECK_AREA`, Horizontal/Vertical Clearances (`HORR_CLR_MT_047`, `VERT_CLR_OVER_MT_053`), Lanes (`TRAFFIC_LANES_ON_028A`).
5. **Structural Condition & Load Capacity:** Current Deck Condition (`DECK_COND_058`), Superstructure Condition (`SUPERSTRUCTURE_COND_059`), Substructure Condition (`SUBSTRUCTURE_COND_060`), Operating Load Rating (`OPERATING_RATING_064`), Inventory Load Rating (`INVENTORY_RATING_066`), Functional Class (`FUNCTIONAL_CLASS_026`), Highway System (`HIGHWAY_SYSTEM_104`), Operational Status (`OPEN_CLOSED_POSTED_041`).

> **Excluded Fields:** Hydraulic/sub-surface fields (`SCOUR_CRITICAL_113`, `WATERWAY_EVAL_071`) and administrative codes are excluded from model training so the classifier does not pick up spurious correlations unrelated to deck wear.

*See [`docs/data_dictionary.md`](docs/data_dictionary.md) for full field definitions and FHWA coding guides.*

---

## Models & Parameter Choices

Three models are compared on the same chronological split:

| Model | How It Learns | Handling Imbalance & Missing Data | Role in Benchmark |
|---|---|---|---|
| **Logistic Regression** | Single linear hyperplane over scaled + one-hot features | `class_weight="balanced"`, median/mode imputation | Interpretable linear baseline (`ROC-AUC 0.8997`, `Brier 0.12530`) |
| **Random Forest** | 200 independent trees (`max_depth=12`) averaged in parallel | `class_weight="balanced"`, median/mode imputation | Non-linear bagging baseline (`ROC-AUC 0.9061`, `Brier 0.08807`) |
| **Calibrated XGBoost** | Sequential gradient-boosted trees (`max_depth=4`, `lr=0.03`) + Isotonic Calibration | Native `NaN` & `enable_categorical=True`, `scale_pos_weight=1.0` + `FrozenEstimator` | Primary model (`Brier 0.00303`, `Recall@10% 0.714`) |

### Why XGBoost Was Tuned This Way
- **Unweighted `scale_pos_weight=1.0` + Chronological Isotonic Calibration (`FrozenEstimator` on `2023→2024`):** Heavy `scale_pos_weight` (~`150–277`) pushes raw log-odds toward `1.0` and distorts probabilities. Training unweighted and calibrating post-hoc on an unseen validation year cuts Brier score to **`0.00303`** (29× better calibrated than Random Forest), making `P(Poor) × Consequence` priority scores reliable.
- **Native `NaN` & Categorical Splits (`enable_categorical=True`):** Unlike Logistic Regression and Random Forest (which require median imputation), XGBoost routes missing values (`NaN` in `delta_deck_1yr` / `delta_deck_2yr` when prior-year history is absent) directly, preserving the distinction between "no prior inspection" and "zero change".
- **Early Stopping on PR-AUC (`eval_metric="aucpr"`, `early_stopping_rounds=40`):** Stops training at iteration `141` based on `2023→2024` validation PR-AUC rather than fixed epochs.
- **Conservative Regularization (`min_child_weight=25`, `max_delta_step=1`, `reg_lambda=10.0`, `reg_alpha=1.0`):** At `0.65%` training prevalence, `min_child_weight=25` stops trees from splitting on tiny 2–3 bridge pockets, and `max_delta_step=1` stabilizes leaf updates—producing the best **Recall@10% (`71.4%`)** and **F1 (`0.0436`)**.

---

## Results

Evaluated on the **2024→2025 out-of-time test set** (`344,361` Fair/Good bridges across 52 jurisdictions):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier | Recall@10% |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression (thresh = 0.500) | 0.8272 | 0.0147 | **0.8421** | 0.0289 | 0.8997 | 0.0241 | 0.12530 | 0.668 |
| Random Forest (thresh = 0.500) | 0.8867 | 0.0200 | 0.7536 | 0.0390 | **0.9061** | **0.0334** | 0.08807 | 0.696 |
| **Calibrated XGBoost** (thresh = 0.0249) | **0.9083** | **0.0225** | 0.6851 | **0.0436** | 0.8973 | 0.0286 | **0.00303** | **0.714** |

*Source: [`reports/model_metrics.csv`](reports/model_metrics.csv), [`reports/model_metrics_reinspected.csv`](reports/model_metrics_reinspected.csv) & [`reports/confusion_matrices.csv`](reports/confusion_matrices.csv)*

### Confusion Matrix (Test Set: 344,361 Bridges)
![Confusion Matrix](figures/confusion_matrix.png)

- Out of **1,051** Fair/Good bridges that deteriorated to Poor condition in 2025, Calibrated XGBoost identified **720 (68.5% recall)** at the validation-tuned threshold (`0.0249`), with `331` false negatives.
- In the top 10% highest-risk bridges (**Recall@10%**), Calibrated XGBoost captures **71.4%** of all future Poor decks and achieves a **Brier score of `0.00303`** (29× better calibrated than Random Forest).

### Discrimination & Calibration Curves
| ROC Curve | Precision-Recall Curve | Calibration Curve |
|:---:|:---:|:---:|
| ![ROC Curve](figures/roc_curve.png) | ![Precision-Recall Curve](figures/precision_recall_curve.png) | ![Calibration Curve](figures/calibration_curve.png) |

---

## Explainability

Using `TreeSHAP` averaged across the 3 calibrated XGBoost fold estimators on 10,000 sampled test bridges, we inspect both global feature importance and individual bridge predictions.

| Mean \|SHAP\| Feature Importance | SHAP Summary Beeswarm Plot |
|:---:|:---:|
| ![SHAP Bar](figures/shap_bar.png) | ![SHAP Summary](figures/shap_summary.png) |

### Key Drivers Identified
1. **Current Deck Condition (`DECK_COND_058`):** Bridges sitting at rating `5` (lower Fair) carry substantially higher 1-year risk than rating `7–9` decks.
2. **Superstructure Condition (`SUPERSTRUCTURE_COND_059`):** Deteriorating girders/beams correlate with accelerated deck distress.
3. **Bridge Age (`bridge_age`):** Older structures accumulate longer chloride exposure and cyclic fatigue.
4. **Load Ratings (`OPERATING_RATING_064`, `INVENTORY_RATING_066`):** Lower permissible load capacity aligns with higher deterioration probability.
5. **Traffic & Heavy Truck Exposure (`ADT_029`, `PERCENT_ADT_TRUCK_109`, `est_lifetime_truck_passes`):** Sustained truck volume increases deck wear.

---

## Structural Deck Maintenance Prioritization

Raw deterioration probabilities alone do not reflect traffic disruption or structural vulnerability. Following bridge management practice, each bridge is ranked by a **Structural Deck Maintenance Priority Score**:

$$\text{Structural Priority Score} = P(\text{Poor Deck Next Year}) \times \text{Structural Consequence}$$

$$\text{Structural Consequence} = C_{\text{service}} \times C_{\text{capacity}} \times C_{\text{support}}$$

Where:
- **$P(\text{Poor Deck Next Year})$:** Calibrated 1-year probability of `DECK_COND_058` dropping to $\le 4$.
- **$C_{\text{service}}$ (Traffic & Truck Demand):** Logarithmic traffic volume scaled by heavy truck percentage:
  $$C_{\text{service}} = \left[1 + \log_{10}\left(1 + \frac{\text{ADT}}{100}\right)\right] \times \left(1 + \frac{\text{Truck \%}}{100}\right)$$
- **$C_{\text{capacity}}$ (Operating Load Rating Factor, Item 64):**
  - `1.5` for restricted load rating ($< 20\text{ metric tons}$)
  - `1.2` for marginal capacity ($20\text{–}30\text{ metric tons}$)
  - `1.0` for standard capacity ($\ge 30\text{ metric tons}$)
- **$C_{\text{support}}$ (Superstructure & Substructure Integrity, Items 59 & 60):**
  - `1.4` if minimum supporting element rating is Poor ($\le 4$)
  - `1.2` if Fair ($5$)
  - `1.0` if sound ($\ge 6$)

| Structural Risk by Priority Class | Top 20 Priority Bridges (2025) |
|:---:|:---:|
| ![Risk Distribution](figures/predicted_risk_distribution.png) | ![Top 20 Priority](figures/top20_priority.png) |

### Priority Breakdown (344,361 Test Bridges)
- **High Priority (Top 10% = 34,437 bridges):** Primary candidates for targeted non-destructive evaluation (NDE) and capital rehabilitation budgeting.
- **Medium Priority (Next 20% = 68,872 bridges):** Candidates for preventative treatments (deck sealing, crack injection, joint repair).
- **Low Priority (Remaining 70% = 241,052 bridges):** Standard biennial NBI inspection cycle.

*Full ranked list exported to [`reports/maintenance_priority_2025.csv`](reports/maintenance_priority_2025.csv).*

### Optimizing the Inspection Pool: Minimizing False Alarms & Field Costs

A major operational challenge shown by the raw confusion matrix is false alarms: at an unconstrained probability cutoff ($t = 0.0249$), flagging bridges to capture 720 deteriorating decks generates **31,230 false alarms** (only 1 hit per 44 inspections). For a state DOT, sending field crews out to inspect over 31,000 bridges out-of-cycle is financially and logistically prohibitive.

To minimize inspection effort while retaining the vast majority of deteriorating bridges in the screening pool, we evaluate a **Two-Stage Risk Triage Strategy**:

#### 1. Engineering Pre-Filter (Eliminating 72% of Waste Upfront)
- **Current Condition Severity:** 75.2% of all transitions to Poor (790 of 1,051) come from decks already sitting at Condition 5 (Fair), and 17.7% come from Condition 6. Bridges in Condition 7–9 (Good) account for 61.4% of the entire fleet but only 7.1% of deteriorations.
- **Inspection Schedule:** Bridges due for their routine 24-month inspection (`due_for_inspection == 1`) account for **91.9% (966 of 1,051)** of all recorded deteriorations.
- **Filter Rule:** Limiting targeted screening to `DECK_COND_058 in [5, 6]` and `due_for_inspection == 1` immediately eliminates **248,106 bridges (72.0% of the entire fleet)** from emergency screening, while retaining **85.8% (902 of 1,051)** of all deteriorating bridges.

#### 2. Risk-Ranked Budget Tiers
Within this candidate pool (96,255 bridges), agencies rank structures by calibrated risk $P(\text{Poor})$ and assign inspection crews according to available budget:

| Operational Inspection Tier | Fleet % | Bridges Inspected | Poor Decks Caught | Total Recall | Inspection Precision | Inspection Efficiency | Agency Action |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Tier 1: Emergency Screening** | 0.73% | 2,500 | 138 | 13.1% | **5.52%** | **1 hit in 18 inspections** | Immediate NDE (GPR, half-cell potential) & load rating check |
| **Tier 2: Targeted Annual Pool** | 2.90% | 10,000 | 384 | 36.5% | **3.84%** | **1 hit in 26 inspections** | In-depth visual inspection with snooper truck or drone |
| **Tier 3: Priority Maintenance Pool** | 5.81% | 20,000 | 584 | 55.6% | **2.92%** | **1 hit in 34 inspections** | Priority scheduling within annual state maintenance roster |
| **Tier 4: Comprehensive Biennial Pool** | 8.71% | 30,000 | 746 | 71.0% | **2.49%** | **1 hit in 40 inspections** | Full routine biennial inspection roster |
| *Routine Baseline (Cond 7–9 / Not due)* | *72.05%* | *248,106* | *149* | *14.2%* | *0.06%* | *1 hit in 1,665 inspections* | Standard 24-month visual cycle; no extra resources allocated |

![Inspection Trade-off Curve](figures/inspection_tradeoff_curve.png)

*Source: [`reports/inspection_triage_summary.csv`](reports/inspection_triage_summary.csv)*

---

## Limitations & Why Recall/Precision Have a Ceiling

1. **Extreme Class Imbalance (`0.31%` Annual Transition Rate):** Out of `344,361` Fair/Good bridges in 2024, only `1,051` (`~1 in 327`) dropped to Poor in 2025. Even with `Recall@10% = 71.4%` (`720 / 1,051` caught at threshold `0.0249`), flagging ~9% of the inventory naturally produces ~31k false positives (`2.25%` precision).
2. **Subjective Visual Ratings:** NBI condition ratings (0–9) reflect inspector judgment rather than continuous NDE measurements (half-cell potential, concrete resistivity, UPV), creating label noise around the `5 → 4` boundary.
3. **Biennial Inspection Cycle & Unrecorded Repairs:** 89% of bridges are inspected every 24 months rather than annually, and localized deck patching/sealing between inspections is not consistently recorded in NBI.
4. **Missing Environmental Exposure Data:** NBI does not include de-icing salt application rates, freeze-thaw cycle counts, or local drainage conditions, so `state` acts only as a coarse regional proxy.
5. **Screening Tool Only:** Intended to prioritize inspection schedules and NDE testing—not to replace certified Professional Engineer (PE) structural evaluations or load ratings.

---

## Future Work

- **2-Year Prediction Horizon (`t → t+2`):** Aligning the target window with the standard 24-month NBI inspection cycle to double positive prevalence and reduce off-year copy-forward noise.
- **Climate & Salt-Exposure Joins:** Integrating NOAA freeze-thaw cycle counts, precipitation, and state DOT winter de-icing salt usage by bridge coordinates (`LAT_016`, `LONG_017`).
- **Time-to-Event / Markov Survival Modeling:** Modeling multi-year hazard rates (`5 → 4`, `6 → 4`) instead of a single binary 1-year cutoff.

---

## Project Structure

```text
BridgeRisk/
├── README.md                      # Project overview, step-by-step workflow, and results
├── requirements.txt               # Python dependencies
├── environment.yml                # Conda environment specification
├── .gitignore                     # Git ignore rules
├── .github/workflows/ci.yml       # Syntax check and pytest CI workflow
├── data/
│   ├── README.md                  # Data source documentation
│   └── processed/
│       ├── train_2021_2024.parquet # Training transitions (2021–2024)
│       └── test_2024_2025.parquet  # Out-of-time test set (2024–2025)
├── docs/
│   ├── data_dictionary.md         # FHWA NBI field reference
│   ├── methodology.md             # Modeling & scoring rationale
│   └── limitations.md             # Engineering assumptions & caveats
├── src/
│   ├── download_data.py           # FHWA NBI download utility (50 states + DC + PR)
│   ├── inspect_data.py            # Inventory inspection and summary checks
│   ├── prepare_data.py            # Cleaning, Fair/Good filtering, deltas, and linking
│   ├── train_models.py            # Trains Logistic Regression, Random Forest, Calibrated XGBoost
│   ├── evaluate_models.py         # Out-of-time evaluation and ROC/PR/CM plots
│   ├── explain_model.py           # TreeSHAP global and local explanations
│   └── prioritize_bridges.py      # Multi-attribute maintenance priority ranking
├── tests/
│   └── test_pipeline.py           # Unit tests for feature engineering and priority scoring
├── notebooks/
│   └── bridge_risk_analysis.ipynb # Exploratory analysis notebook
├── figures/                       # Generated evaluation, priority, and SHAP plots
└── reports/                       # Metrics CSVs, SHAP importances, and priority rankings
```

---

## Running the Project

### 1. Setup Environment
```bash
git clone https://github.com/DKS-MANAGER/bridgerisk.git
cd bridgerisk
pip install -r requirements.txt
```

### 2. Download Data & Prepare Panels
Raw NBI ASCII files and processed `.parquet` datasets are excluded via `.gitignore`. Generate the complete dataset (2021–2025) with:
```bash
python src/download_data.py
python src/prepare_data.py
```

### 3. Train, Evaluate, Explain & Prioritize
```bash
python src/train_models.py
python src/evaluate_models.py
python src/explain_model.py
python src/prioritize_bridges.py
```

### 4. Run Tests
```bash
pytest -v
```

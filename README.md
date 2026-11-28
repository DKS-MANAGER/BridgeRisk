# BridgeRisk

One-year-ahead highway bridge deck deterioration prediction and maintenance prioritization using FHWA National Bridge Inventory (NBI) data (2021–2025), Calibrated XGBoost, and SHAP.

**Author:** Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)

---

## Why I Built This

Highway bridge decks take a beating every day from seasonal freeze-thaw cycles, de-icing salts, moisture seepage, and millions of heavy truck axle passes. In the US, bridge inspectors visually rate bridge decks on a 0 to 9 integer scale defined by the Federal Highway Administration (FHWA NBI Item 58). Once a deck drops to **$\le 4$**, it is officially classified as **Poor** (structurally deficient), which triggers expensive emergency repairs, load postings, or full deck replacement.

From a civil engineering standpoint, deck rehabilitation at Condition 5 (Fair) costs around \$5–\$10 per square foot (applying penetrating silane sealers, thin polymer overlays, or minor patch work), whereas full deck replacement after extensive rebar corrosion costs \$150–\$300 per square foot. 

State Departments of Transportation (DOTs) manage tens of thousands of bridges with limited inspection crews and tight budgets. Most agencies operate reactively: they wait until a bridge is already rated Poor before scheduling major intervention. 

I built this project to answer a practical asset management question:  
**Can we predict which Fair/Good bridge decks (`> 4`) will cross into Poor condition (`<= 4`) exactly one year in advance, and how can we prioritize them so inspectors aren't overwhelmed by false alarms?**

---

## How I Built This (Step-by-Step)

```
FHWA NBI Raw Records (2021–2025, 50 States + DC + PR)
  │
  ├── 1. Data Cleaning & Linking
  │    - Drop culverts & non-deck structures (Item 58 is 'N' or NaN)
  │    - Drop bridges already rated <= 4 (focus purely on genuine transitions)
  │    - Link consecutive inspection cycles for each bridge (year t -> year t+1)
  │
  ├── 2. Civil Engineering Feature Extraction
  │    - Past degradation rates (1-year and 2-year condition deltas)
  │    - Structure age & time since last major rehabilitation (Item 106)
  │    - Traffic demand & cumulative truck fatigue (Item 29 ADT, Item 109 Truck %)
  │    - Routine inspection cycle tracking (months since last inspect, due status)
  │
  ├── 3. Chronological Train / Test Partitioning
  │    - Train Set: 2021→2022, 2022→2023, 2023→2024 (461,513 reinspected records)
  │    - Test Set: 2024→2025 out-of-time future year (344,361 bridges)
  │
  ├── 4. Modeling & Calibration
  │    - Baselines: Balanced Logistic Regression & Random Forest (200 trees)
  │    - Primary Model: XGBoost (depth=4, lr=0.03, unweighted scale_pos_weight=1.0)
  │    - Post-hoc Isotonic Calibration using FrozenEstimator on 2023→2024 validation split
  │
  ├── 5. Explainability & Validation
  │    - TreeSHAP feature attribution across calibration folds
  │    - Out-of-time evaluation on unseen 2025 data (ROC, PR, Brier score, Recall@10%)
  │
  └── 6. Decision Support & Resource Optimization
       - Multi-attribute Structural Priority Score: P(Poor) × C_service × C_capacity × C_support
       - Two-Stage Inspection Triage to slash false alarms for field inspection crews
```

### 1. Data Collection (`src/download_data.py`)
I wrote a Python script to download official FHWA National Bridge Inventory files for 2021 through 2025 across all 50 US states, DC, and Puerto Rico. The FHWA site uses a session disclaimer cookie and provides national ZIP archives for 2021–2024 and delimited files for 2025. The script downloads each archive once, checks checksums, and extracts the individual state records into `data/raw/extracted/`.

### 2. Cleaning, Filtering, and the "Persistence" Trap (`src/prepare_data.py`)
A common mistake in infrastructure ML is training on the entire bridge inventory without filtering out bridges already in poor condition. 
- If you leave bridges rated $\le 4$ in the dataset, your model achieves an unrealistically high 99%+ ROC-AUC simply by learning **state persistence** (a broken bridge usually stays broken next year). 
- To make the model solve the actual engineering problem, I filtered the inventory strictly to **Fair and Good decks (`DECK_COND_058 > 4`)** with valid consecutive inspections.
- Culverts and non-deck structures (coded as `'N'`) were dropped.
- For bridges without prior inspection history (e.g., 2021 baseline), condition deltas (`delta_deck_1yr`, `delta_deck_2yr`) were set to `np.nan` rather than `0.0`. Imputing `0.0` wrongly tells the model the bridge experienced zero degradation, whereas `np.nan` lets tree algorithms route missing history appropriately.

### 3. Chronological Splitting (No Random Row Leakage)
Bridges do not deteriorate independently in random order. A bridge's condition in 2024 is directly linked to its condition in 2023. If you use a standard random 80/20 train/test split, you leak future inspections of the same bridge into training when predicting earlier years.
Instead, I used a strict **chronological out-of-time split**:
- **Training Set (2021–2024):** 461,513 transitions (0.65% positive rate).
- **Validation Year (2023→2024):** Used for early stopping, probability calibration, and threshold selection.
- **Out-of-Time Test Set (2024→2025):** 344,361 Fair/Good bridges evaluated on an unseen future inspection year (0.31% positive rate).

### 4. Handling Extreme Imbalance & Probability Calibration (`src/train_models.py`)
In any given year, only ~0.31% of Fair/Good bridge decks drop to Poor condition (roughly 1 in 327 bridges). 
- Initially, using XGBoost's `scale_pos_weight ≈ 270` helped the trees find minority positive splits, but it completely distorted the output probabilities, pushing predicted risks close to 1.0 even for low-risk bridges.
- To fix this, I trained XGBoost unweighted (`scale_pos_weight=1.0`) with early stopping on PR-AUC, and wrapped it in a 3-fold **Isotonic CalibratedClassifierCV** (using `FrozenEstimator` so the base trees weren't refit on the small fold slices).
- This brought the test **Brier score down to `0.00303`**—29× better calibrated than Random Forest—making the probabilities reliable for downstream maintenance ranking.

### 5. Multi-Attribute Priority Scoring (`src/prioritize_bridges.py`)
A rural county bridge carrying 50 farm trucks per day and an interstate bridge carrying 60,000 vehicles per day might both have a 10% risk of deck deterioration. Treating them identically is bad asset management.
I combined predicted probability with physical consequence multipliers:
$$\text{Structural Priority Score} = P(\text{Poor Deck Next Year}) \times C_{\text{service}} \times C_{\text{capacity}} \times C_{\text{support}}$$

### 6. Solving the False Alarm Dilemma (Two-Stage Inspection Triage)
At a flat classification threshold ($t = 0.0249$), flagging bridges catches 720 poor decks but generates **31,230 false alarms** (only 1 in 44 inspections is a real hit). No DOT can afford to send field crews out to 31,000 bridges out-of-cycle.
By analyzing where real deteriorating bridges actually come from, I designed a **Two-Stage Inspection Triage**:
1. Pre-filter by Condition 5–6 and routine inspection due status (eliminating 72% of the fleet upfront).
2. Rank the remaining candidates by model risk to fit realistic agency inspection budgets (yielding 1 hit per 18 to 26 inspections).

---

## Dataset Overview

Records cover all **50 US States, DC, and Puerto Rico (2021–2025)** from the Federal Highway Administration NBI database:

| Split | Inspection Transitions | Bridge Records | New Poor Decks Next Year | Transition Rate |
|:---|:---:|---:|---:|---:|
| **Training (Reinspected)** | 2021→2022, 2022→2023, 2023→2024 | **461,513** | 3,015 | 0.65% |
| **Test (Out-of-Time)** | 2024→2025 (Unseen Future Year) | **344,361** | 1,051 | 0.31% |

---

## Features & Physical Engineering Logic

I mapped 21 numerical and 11 categorical features from NBI fields based on deck wear mechanisms:

1. **Past Condition History:** 1-year change (`delta_deck_1yr`), 2-year change (`delta_deck_2yr`). If a bridge already dropped from rating 7 to 6 last year, its risk of continuing down to 4 is much higher than a stable deck.
2. **Cumulative Fatigue & Traffic:** Average Daily Traffic (`ADT_029`), Heavy Truck Percentage (`PERCENT_ADT_TRUCK_109`), and estimated lifetime truck passes (`bridge_age * ADT * Truck% * 365`). Heavy commercial axle repetitions drive cyclic tensile flexure, micro-cracking, and punch-through spalling.
3. **Structure Age & Protection:** Bridge Age (`YEAR_BUILT_027`), Years Since Major Rehabilitation (`YEAR_RECONSTRUCTED_106`), Deck Protection (`DECK_PROTECTION_108C`, e.g. epoxy-coated rebar, cathodic protection), Wearing Surface (`SURFACE_TYPE_108A`, e.g. latex modified concrete, asphalt with membrane), Structure Material Kind (`STRUCTURE_KIND_043A`), and Design Type (`STRUCTURE_TYPE_043B`).
4. **Deck Geometry & Slenderness:** Span-to-width ratio (`span_to_width_ratio`), Maximum Span Length (`MAX_SPAN_LEN_MT_048`), Total Length (`STRUCTURE_LEN_MT_049`), Deck Width (`DECK_WIDTH_MT_052`), Roadway Width (`ROADWAY_WIDTH_MT_051`), Number of Spans (`MAIN_UNIT_SPANS_045`), and `DECK_AREA`.
5. **Structural Ratings & Load Margins:** Current Deck Condition (`DECK_COND_058`), Superstructure Condition (`SUPERSTRUCTURE_COND_059`), Substructure Condition (`SUBSTRUCTURE_COND_060`), Operating Load Rating (`OPERATING_RATING_064`), Inventory Load Rating (`INVENTORY_RATING_066`), Functional Classification (`FUNCTIONAL_CLASS_026`), and Posted Status (`OPEN_CLOSED_POSTED_041`).
6. **Inspection Schedule Tracking:** Months since last inspection (`months_since_last_inspect`) and routine inspection due flag (`due_for_inspection`).

> **Excluded Fields:** Scour criticality (`SCOUR_CRITICAL_113`) and waterway adequacy (`WATERWAY_EVAL_071`) relate to riverbed hydraulics and pier substructures, not deck wear. Leaving them out prevents the model from latching onto spurious correlations.

---

## Models & Benchmark

I compared three models on the exact same chronological split:

| Model | How It Works | How It Handles Missing Data & Imbalance | Role in Benchmark |
|:---|:---|:---|:---|
| **Logistic Regression** | Single linear decision boundary over scaled features | `class_weight='balanced'`, median/mode imputation | Interpretable linear baseline |
| **Random Forest** | 200 independent trees (`max_depth=12`) averaged in parallel | `class_weight='balanced'`, median/mode imputation | Non-linear bagging baseline |
| **Calibrated XGBoost** | Sequential gradient boosted trees (`max_depth=4`, `lr=0.03`) + Isotonic Calibration | Native `NaN` routing, `enable_categorical=True`, post-hoc isotonic calibration | Primary production model |

### Model Benchmark on 2024→2025 Out-of-Time Test Set (344,361 Bridges)

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Recall@10% |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.500 | 0.8272 | 0.0147 | **0.8421** | 0.0289 | 0.8997 | 0.0241 | 0.12530 | 0.668 |
| Random Forest | 0.500 | 0.8867 | 0.0200 | 0.7536 | 0.0390 | **0.9061** | **0.0334** | 0.08807 | 0.696 |
| **Calibrated XGBoost** | 0.0249 | **0.9083** | **0.0225** | 0.6851 | **0.0436** | 0.8973 | 0.0286 | **0.00303** | **0.714** |

*Source: [`reports/model_metrics.csv`](reports/model_metrics.csv)*

### Confusion Matrices (Test Set: 344,361 Bridges)
![Confusion Matrix](figures/confusion_matrix.png)

### Key Observations:
- **Why Logistic Regression's high recall is misleading:** At threshold 0.50, Logistic Regression catches 885 poor decks, but flags **59,355 false alarms** (precision: 1.47%). An inspector would have to check 68 bridges to find 1 genuinely deteriorating deck.
- **Why XGBoost won on Brier score & Recall@10%:** Calibrated XGBoost cut the Brier score down to **`0.00303`** (29× lower than Random Forest and 41× lower than Logistic Regression). In the highest-risk 10% of the fleet, it catches **71.4%** of all deteriorating decks, making risk percentiles genuinely dependable.

### Diagnostic Curves (Test Set)
| ROC Curve | Precision-Recall Curve | Calibration Curve |
|:---:|:---:|:---:|
| ![ROC Curve](figures/roc_curve.png) | ![Precision-Recall Curve](figures/precision_recall_curve.png) | ![Calibration Curve](figures/calibration_curve.png) |

---

## Explainability (SHAP Analysis)

To understand what physical factors drive predictions, I used `TreeSHAP` averaged across the calibrated fold estimators on 10,000 sampled test bridges.

| Mean \|SHAP\| Feature Importance | SHAP Summary Beeswarm Plot |
|:---:|:---:|
| ![SHAP Bar](figures/shap_bar.png) | ![SHAP Summary](figures/shap_summary.png) |

### Engineering Insights from SHAP:
1. **Current Deck Condition (`DECK_COND_058`):** Far and away the most dominant feature (mean |SHAP| = 1.25). Bridges sitting at rating 5 (lower Fair) have a steep positive push toward deterioration compared to rating 7–8 decks.
2. **State Location (`state`):** Second most important feature (mean |SHAP| = 0.53). States in the northern freeze-thaw snow belt (Michigan, Pennsylvania, Ohio) show significantly higher deterioration hazards due to heavy road salt and continuous thermal contraction cracking compared to southern states.
3. **Superstructure Distress (`SUPERSTRUCTURE_COND_059`):** Deteriorating steel girders or concrete beams correlate with deck distress, often reflecting joint leakage where water penetrates down through expansion dams.
4. **Deck Structure & Protection (`DECK_STRUCTURE_TYPE_107`, `DECK_PROTECTION_108C`):** Concrete cast-in-place decks without protective epoxy or membranes show higher hazard than protected decks.
5. **Bridge Age (`bridge_age`):** Older bridges show consistently higher degradation odds due to cumulative chloride ingress reaching reinforcing steel.

---

## Structural Deck Maintenance Prioritization

Raw deterioration probability is only half the picture. In bridge management, consequence matters just as much as probability:

$$\text{Structural Priority Score} = P(\text{Poor Deck Next Year}) \times C_{\text{service}} \times C_{\text{capacity}} \times C_{\text{support}}$$

Where:
- **$P(\text{Poor Deck Next Year})$:** Calibrated 1-year ML probability of dropping to $\le 4$.
- **$C_{\text{service}}$ (Traffic & Heavy Truck Demand):** Logarithmic traffic volume scaled by truck percentage:
  $$C_{\text{service}} = \left[1 + \log_{10}\left(1 + \frac{\text{ADT}}{100}\right)\right] \times \left(1 + \frac{\text{Truck \%}}{100}\right)$$
- **$C_{\text{capacity}}$ (Operating Load Rating Factor, Item 64):**
  - `1.5` for restricted load rating ($< 20\text{ metric tons}$)
  - `1.2` for marginal capacity ($20\text{–}30\text{ metric tons}$)
  - `1.0` for standard capacity ($\ge 30\text{ metric tons}$)
- **$C_{\text{support}}$ (Superstructure & Substructure Integrity, Items 59 & 60):**
  - `1.4` if minimum support rating is Poor ($\le 4$)
  - `1.2` if Fair ($5$)
  - `1.0` if sound ($\ge 6$)

| Risk Distribution by Priority Class | Top 20 Priority Bridges (2025) |
|:---:|:---:|
| ![Risk Distribution](figures/predicted_risk_distribution.png) | ![Top 20 Priority](figures/top20_priority.png) |

### Fleet Breakdown (344,361 Test Bridges)
- **High Priority (Top 10% = 34,437 bridges):** Prime candidates for non-destructive evaluation (NDE: ground-penetrating radar, half-cell potential) and capital repair budgeting.
- **Medium Priority (Next 20% = 68,872 bridges):** Candidates for preventative maintenance (surface sealing, crack injection, joint resealing).
- **Low Priority (Remaining 70% = 241,052 bridges):** Kept on the standard routine 24-month visual inspection roster.

*Full ranked list saved in [`reports/maintenance_priority_2025.csv`](reports/maintenance_priority_2025.csv).*

---

## Optimizing the Inspection Pool: Cutting Down False Alarms

A central finding from the confusion matrix was the false alarm issue: flagging bridges with a flat probability cutoff ($t = 0.0249$) produces **31,230 false alarms** to catch 720 bridges. 

To solve this, I dug into the test set data to see where the 1,051 deteriorating bridges actually came from:

1. **Condition Rating Breakdown:**
   - **Condition 5 (Fair):** 42,952 bridges (12.5% of the fleet) hold **790 of all 1,051 transitions (75.2%)**.
   - **Condition 6 (Satisfactory):** 89,898 bridges (26.1% of fleet) hold **186 transitions (17.7%)**.
   - **Condition 7–9 (Good/Excellent):** 211,511 bridges (**61.4% of the fleet**) hold only **75 transitions (7.1%)**.
   - **Takeaway:** Over **92.9%** of all deteriorating decks come from bridges already rated 5 or 6. Condition 7–9 decks almost never drop to Poor in a single year.

2. **24-Month Routine Inspection Cycle:**
   - **Due for inspection ($\ge 24$ months):** Holds **966 of 1,051 deteriorations (91.9%)**.
   - **Not due ($< 24$ months):** Holds only 85 deteriorations (because ratings are simply copied forward in off-cycle years unless an emergency inspection happens).

### The Two-Stage Inspection Triage Strategy

```
Step 1: Engineering Pre-Filter
        Only evaluate bridges where DECK_COND_058 in [5, 6] AND due_for_inspection == 1
        -> Drops 248,106 bridges (72% of fleet) from emergency review upfront
        -> Retains 96,255 candidate bridges containing 85.8% (902 / 1,051) of all deteriorating decks

Step 2: Risk-Ranked Budget Tiers
        Rank candidate bridges by Calibrated XGBoost risk to allocate inspection crews:
```

| Operational Tier | Fleet % | Bridges Inspected | Poor Decks Caught | Total Recall | Inspection Precision | Inspection Efficiency | Recommended DOT Action |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Tier 1: Emergency Screening** | **0.73%** | **2,500** | **138** | 13.1% | **5.52%** | **1 hit in 18 inspections** | Immediate NDE testing & load rating check |
| **Tier 2: Targeted Annual Pool** | **2.90%** | **10,000** | **384** | **36.5%** | **3.84%** | **1 hit in 26 inspections** | In-depth visual inspection with snooper truck or drone |
| **Tier 3: Priority Maintenance Pool** | **5.81%** | **20,000** | **584** | **55.6%** | **2.92%** | **1 hit in 34 inspections** | Priority scheduling within annual state maintenance roster |
| **Tier 4: Comprehensive Biennial Pool** | **8.71%** | **30,000** | **746** | **71.0%** | **2.49%** | **1 hit in 40 inspections** | Full routine biennial inspection roster |
| *Routine Baseline (Cond 7–9 / Not due)* | *72.05%* | *248,106* | *149* | *14.2%* | *0.06%* | *1 hit in 1,665 inspections* | Standard 24-month visual cycle; no extra resources spent |

![Inspection Trade-off Curve](figures/inspection_tradeoff_curve.png)

*Source: [`reports/inspection_triage_summary.csv`](reports/inspection_triage_summary.csv)*

---

## Limitations & Lessons Learned

1. **Extreme Imbalance (0.31% Transition Rate):** Out of 344,361 Fair/Good bridges, only 1,051 crossed into Poor condition in 2025. When events are this rare, a flat classification threshold is mathematically guaranteed to generate high false positives if you want decent recall. Budget-capped ranking is the only practical way to use ML predictions here.
2. **Subjective Visual Inspection Ratings:** NBI condition ratings (0–9) are assigned by human inspectors looking at deck surfaces, not continuous sensor readings. Two inspectors might look at the same moderate spall and rate it a 5 versus a 4, introducing unavoidable label noise near the classification boundary.
3. **Off-Cycle Rating Carryover:** Because 89% of bridges are inspected every 2 years rather than annually, NBI records carry forward old ratings in off-cycle years. This dilutes the annual transition rate and hides the exact month when deterioration occurred.
4. **Missing Environmental Exposure Data:** The NBI database records bridge coordinates and state codes, but does not record local freeze-thaw cycles, millimeters of de-icing brine applied per winter, or drainage deck ponding. `state` serves only as a rough regional proxy.
5. **Decision Support, Not Replacement:** This tool is designed to help transportation engineers prioritize which bridges need NDE testing or scheduled maintenance first—it does not replace an on-site structural evaluation by a licensed Professional Engineer (PE).

---

## Project Structure

```text
BridgeRisk/
├── README.md                      # Project documentation and engineering results
├── requirements.txt               # Dependencies
├── environment.yml                # Conda environment
├── .gitignore                     # Git rules (excludes data/ and large model binaries)
├── .github/workflows/ci.yml       # Automated pytest CI workflow
├── data/
│   ├── README.md                  # Data acquisition notes
│   └── processed/                 # Parquet panels (train 2021-2024, test 2024-2025)
├── docs/
│   ├── data_dictionary.md         # FHWA NBI field descriptions
│   ├── methodology.md             # Modeling decisions and calibration details
│   └── limitations.md             # Civil engineering assumptions & caveats
├── src/
│   ├── download_data.py           # FHWA NBI downloader (50 states + DC + PR)
│   ├── inspect_data.py            # Summary statistics check
│   ├── prepare_data.py            # Data cleaning, delta calculation, panel linking
│   ├── train_models.py            # Model training & isotonic calibration
│   ├── evaluate_models.py         # Out-of-time evaluation, ROC/PR curves
│   ├── explain_model.py           # TreeSHAP feature attribution
│   └── prioritize_bridges.py      # Consequence scoring & inspection triage
├── tests/
│   └── test_pipeline.py           # Unit tests (4 passed)
├── notebooks/
│   └── bridge_risk_analysis.ipynb # Complete end-to-end master analysis notebook
├── figures/                       # Publication-grade plots (300 DPI)
└── reports/                       # Metrics CSVs, priority rankings, triage summary
```

---

## How to Run

### 1. Environment Setup
```bash
git clone https://github.com/DKS-MANAGER/bridgerisk.git
cd bridgerisk
pip install -r requirements.txt
```

### 2. Run the Full Pipeline
```bash
python src/download_data.py
python src/prepare_data.py
python src/train_models.py
python src/evaluate_models.py
python src/explain_model.py
python src/prioritize_bridges.py
```

### 3. Run the Master Jupyter Notebook
You can also open and run the entire analytical story in one place:
```bash
jupyter notebook notebooks/bridge_risk_analysis.ipynb
```

### 4. Run Unit Tests
```bash
python -m pytest -v
```

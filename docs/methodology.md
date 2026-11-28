# Methodology & Modeling Decisions

**Author:** Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)

---

## 1. Understanding Bridge Deck Ratings

The Federal Highway Administration (FHWA) National Bridge Inventory (NBI) tracks bridge condition ratings on a 0 to 9 integer scale (NBI Item 58):
- **9:** Excellent condition (brand new deck)
- **7–8:** Good condition (minor surface wear, no structural distress)
- **5–6:** Fair condition (minor to moderate hairline cracks, light spalling, early corrosion initiation)
- **0–4:** Poor condition (delamination, extensive spalling, section loss in reinforcing steel; officially *Structurally Deficient* under 23 CFR 490)

These ratings come from routine visual inspections conducted by certified bridge inspectors. While they represent professional engineering assessments, they are qualitative scores rather than continuous sensor readings.

---

## 2. Why Predict Rating $\le 4$?

Federal bridge performance reporting defines bridges rated **$\le 4$** as Poor. When a bridge enters this category, state transportation departments face mandatory federal reporting, load restrictions, and costly capital rehabilitation (\$150–\$300 per square foot for deck replacement).

If an agency catches a bridge while it is still in Condition 5 (Fair), preventative maintenance like applying a silane water repellent, crack sealers, or a thin polymer overlay costs only \$5–\$10 per square foot. I set the target to predict which Fair/Good bridges will cross into Poor condition *one year in advance* so maintenance engineers can intervene before full deck reconstruction is needed.

---

## 3. The "Persistence" Trap in Infrastructure ML

When I started setting up the training pipeline, I realized a major methodological pitfall:
- If you include bridges that are already rated $\le 4$ in your training data, a machine learning model easily gets a 99%+ ROC-AUC simply by predicting that a poor bridge will stay poor next year. This is **state persistence**, not deterioration prediction.
- To make the model solve the actual engineering problem, I filtered the inventory to decks that were in **Fair or Good condition (`DECK_COND_058 > 4`)** at year $t$.
- Similarly, culverts and non-deck structures (coded as `'N'`) were dropped because they do not have bridge decks.

---

## 4. Chronological Out-of-Time Splitting

In standard machine learning tutorials, data is usually split using `train_test_split(test_size=0.2, random_state=42)`. Doing that here would be fundamentally wrong:
- Bridge deterioration is a time-series process. A bridge's condition in 2024 depends on its condition in 2023.
- If you shuffle records randomly, the model might see bridge A's 2024 inspection during training and use that to predict bridge A's 2022 condition. This leaks future information into the past.
- To simulate how an agency would actually use the model, I used a **chronological out-of-time split**:
  - **Training Set (2021–2024):** 461,513 consecutively reinspected transitions.
  - **Validation Year (2023→2024):** Used for tuning early stopping, calibrating probabilities, and picking decision thresholds.
  - **Test Set (2024→2025):** 344,361 Fair/Good bridges evaluated on an unseen future inspection cycle.

---

## 5. Model Architectures & Parameter Choices

I benchmarked three models on the exact same chronological split:

### 1. Logistic Regression
A linear baseline trained with `class_weight='balanced'` on scaled numerical features and one-hot encoded categories. It gives an interpretable hyperplane, but cannot model non-linear interactions (e.g. how high truck percentages accelerate deterioration much faster on older bridges than on newer ones).

### 2. Random Forest
An ensemble of 200 trees (`max_depth=12`, `class_weight='balanced'`). It captures non-linear relationships and interactions without prone to overfitting, serving as a solid bagging baseline.

### 3. Calibrated XGBoost
Gradient boosted trees configured with shallow depth (`max_depth=4`), low learning rate (`0.03`), and minimum child weight (`25`). 
- **Handling Missing History (`NaN`):** In NBI data, missing previous inspections (e.g., 2021 baseline where no 2020 file exists) should not be filled with `0.0`, because that tricks the model into thinking there was zero condition loss. XGBoost handles `NaN` values natively without artificial imputation.
- **Why Isotonic Calibration Was Necessary:** In a dataset with 0.31% positive prevalence, setting `scale_pos_weight ≈ 270` helped trees find minority splits, but pushed raw predicted probabilities close to 1.0. To produce reliable probabilities, I trained XGBoost unweighted (`scale_pos_weight=1.0`) and calibrated it post-hoc on the 2023→2024 validation split using `CalibratedClassifierCV(FrozenEstimator(xgb_model), method="isotonic")`. This brought the Brier score down to **`0.00303`** (29× better than Random Forest).

---

## 6. Why I Used TreeSHAP

Standard tree feature importances (Gini impurity or split gain) only show global ranking, are biased toward high-cardinality features, and don't tell you the direction of an effect.

I used `shap.TreeExplainer` (averaged across the calibration fold estimators on 10,000 sampled test bridges) because it explains **individual bridge predictions**:
- It answers: *"Why did the model flag bridge MI_000000000006320 as high risk?"* (e.g. current deck condition = 5 pushed risk up by +1.24, structure age = 54 years pushed it up by +0.31, lack of membrane protection pushed it up by +0.18).
- This level of explainability is essential if you want a DOT maintenance engineer to trust model recommendations.

---

## 7. Multi-Attribute Priority Scoring

Raw deterioration risk is not enough to prioritize maintenance. An interstate bridge carrying 60,000 vehicles per day has far higher structural and economic consequence if it fails than a rural county crossing carrying 50 farm trucks per day.

I designed a **Structural Priority Score**:
$$\text{Priority Score} = P(\text{Poor}) \times C_{\text{service}} \times C_{\text{capacity}} \times C_{\text{support}}$$

1. **$C_{\text{service}}$ (Traffic Demand):** Scales logarithmically with Average Daily Traffic (ADT) and linearly with truck percentage to reflect heavy axle fatigue and commuter disruption.
2. **$C_{\text{capacity}}$ (Operating Rating):** Flags load-carrying vulnerability (Item 64). Bridges with operating ratings $< 20\text{ metric tons}$ receive a $1.5\times$ penalty.
3. **$C_{\text{support}}$ (Superstructure & Substructure):** A deteriorating deck on failing piers or cracked steel girders (Item 59/60 $\le 4$) is far more dangerous than on sound supports, receiving a $1.4\times$ penalty.

---

## 8. Solving the False Alarm Dilemma (Two-Stage Triage)

At a flat classification threshold ($t = 0.0249$), flagging bridges catches 720 poor decks but generates **31,230 false alarms** (only 1 hit per 44 inspections). Field inspection crews cannot inspect 31,000 bridges out-of-cycle.

Analyzing the empirical data revealed two facts:
1. **92.9% of all new Poor decks** come from bridges already in Condition 5 (Fair) or 6 (Satisfactory). Condition 7–9 bridges almost never drop to Poor in one year.
2. **91.9% of all recorded drops** happen on bridges due for their routine 24-month inspection cycle.

By implementing a **Two-Stage Triage**:
- **Stage 1:** Pre-filter candidate bridges to `DECK_COND_058 in [5, 6]` and `due_for_inspection == 1`. This eliminates 72% of the fleet (248k bridges) from emergency screening upfront with almost zero loss.
- **Stage 2:** Rank the remaining candidates by calibrated model risk. Agencies can inspect top 2,500 bridges (achieving **5.52% precision / 1 hit per 18 inspections**) or top 10,000 bridges (catching **36.5% of all deteriorating decks**) within their existing annual inspection capacity.

# Project Assumptions & Limitations

**Author:** Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)

---

Every applied engineering model relies on practical assumptions. Being upfront about what the model can and cannot do is essential for real-world deployment:

## 1. Visual Inspection Ratings Are Subjective
NBI deck condition ratings (0–9) are assigned by human bridge inspectors during visual walkthroughs. They are not direct sensor measurements like half-cell corrosion potential, ground-penetrating radar (GPR) scans, or ultrasonic pulse velocity (UPV). Two inspectors may examine the same bridge deck with minor surface spalling and rate it a 5 versus a 4. This creates inherent label noise right around the critical Poor cutoff boundary.

## 2. Off-Cycle Rating Carryover (The Biennial Cycle Effect)
Federal regulations mandate routine bridge inspections every 24 months for the vast majority of highway bridges (~89%). In off-cycle years, state DOTs typically carry forward the previous year's condition rating in their federal data submission. This means:
- Deterioration that occurred gradually across two years is often recorded as an abrupt one-year drop when the inspector finally visits.
- Annual transition rates (0.31%–0.65%) are diluted by the bridges that were not physically reinspected that year.

## 3. Unrecorded Preventative Maintenance
State DOTs frequently perform minor bridge maintenance (such as crack sealing, joint repair, or washing salt residue) that does not rise to the level of federal capital reporting (NBI Item 106). If a bridge was predicted to drop from 5 to 4 but the local county crew sealed the deck in the meantime, the model's prediction may appear as a "False Positive" in the data even though the structural risk was genuine.

## 4. Missing Direct Environmental Exposure Data
The NBI records bridge geographic coordinates (`LAT_016`, `LONG_017`) and state codes, but does not track local microclimate factors:
- Exact number of winter freeze-thaw cycles per season.
- Metric tons of chemical de-icing salt (NaCl / CaCl₂) spread on the bridge deck.
- Deck drainage ponding conditions.

Using `state` as a categorical feature acts as a helpful regional proxy (e.g. northern snow-belt states have higher hazards than southern states), but it cannot capture localized microclimate variations within a single state.

## 5. False Alarms Under Extreme Class Imbalance
In an inventory of 344,361 Fair/Good bridges, only 1,051 drop to Poor condition in a single year (0.31% positive prevalence). 
- When events are this rare, using a standard binary classification threshold (like $t = 0.50$ or $0.025$) produces tens of thousands of false alarms if you target high recall.
- This is why flat classification thresholds should never be used directly to dispatch inspection crews. Transportation agencies must use tiered, capacity-constrained ranking (e.g. inspecting the top 2,500 or top 10,000 highest-risk bridges) combined with condition pre-filtering.

## 6. Decision Support, Not Engineering Replacement
This machine learning model is intended as a **screening and prioritization tool**:
- It helps DOT maintenance divisions decide which bridges to test first with non-destructive evaluation (NDE) or schedule for early visual review.
- It does **not** replace on-site physical inspections, nor does it override the professional judgment of a licensed Professional Engineer (PE).

# Raw Data Download Instructions

**Author:** Divyansh Kumar Singh (DKS) · M.Tech Civil Engineering (Hydraulic), IIT Kanpur  
**GitHub:** [DKS-MANAGER](https://github.com/DKS-MANAGER)

## Data Source
Official Federal Highway Administration (FHWA) National Bridge Inventory (NBI) ASCII files:
`https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm`

## Geographic Coverage (2021–2025)
The dataset covers **all 50 US States, the District of Columbia, and Puerto Rico**, capturing diverse environmental corridors:
- **Northern Freeze-Thaw & Salt Belts:** Heavy winter road salt and thermal contraction (Michigan, Pennsylvania, Ohio, New York).
- **Marine & Coastal Corridors:** Airborne chloride penetration and high humidity (Florida, California, Texas, Hawaii).
- **High-Volume Freight Corridors:** Heavy interstate truck axle repetition (Illinois, Indiana, Georgia).

## How to Download
To download raw archive files automatically from FHWA:
```bash
python src/download_data.py
```

The script retrieves:
- 2021–2024: FHWA national ZIP archives (`{year}del.zip`) and extracts state records to `data/raw/extracted/{year}/`.
- 2025: State delimited files (`{state}25.txt`) to `data/raw/extracted/2025/`.

## Processed Data
Running `python src/prepare_data.py` generates the parquet panels:
- `data/processed/train_2021_2024.parquet`: 461,513 consecutive annual transition pairs across 2021–2024 (filtered to reinspected Fair/Good bridges).
- `data/processed/test_2024_2025.parquet`: 344,361 Fair/Good bridges evaluated out-of-time (features from 2024, condition observed in 2025).

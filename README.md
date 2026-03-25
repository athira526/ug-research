# UG Research Restart

This project is a full local prototype for the waste-management research stack:

1. Data layer
2. Waste detection layer
3. Waste metadata generation layer
4. Confidence routing layer
5. Route optimization layer
6. Blockchain layer
7. API and dashboard layer

## Data Layer

The project preprocesses TrashNet and TACO into a shared 6-class label space:

- `cardboard`
- `glass`
- `metal`
- `paper`
- `plastic`
- `trash`

Expected raw-data layout:

```text
data/
  raw/
    trashnet/
      cardboard/
      glass/
      metal/
      paper/
      plastic/
      trash/
    taco/
      annotations.json
      images/...
```

TrashNet can also be loaded directly from Hugging Face instead of a manual local folder export. The preparation and training scripts will automatically use `garythung/trashnet` when `data/raw/trashnet` is empty:

```bash
python scripts/prepare_data.py --taco-dir "path/to/taco"
python scripts/run_comparative_experiments.py --taco-dir "path/to/taco" --epochs 10
```

You can override the dataset id or split with:

```bash
python scripts/prepare_data.py \
  --trashnet-hf-dataset garythung/trashnet \
  --trashnet-hf-split train
```

Main data scripts:

- `python scripts/prepare_data.py`
- `python scripts/run_comparative_experiments.py --epochs 10`

The data layer exports:

- classifier manifests for:
  - `trashnet_to_taco`
  - `taco_to_trashnet`
  - `combined_to_taco`
- detector exports in YOLO and COCO-friendly layouts
- TACO mapping audit files

## Waste Detection Layer

The comparative model scaffold includes:

- `YOLOv8n`
- `YOLOv8m`
- `EfficientDet-D0`
- `MobileNetV3 Small`

Artifacts are written under `results/`:

- `results/metrics/...`
- `results/predictions/...`
- `results/reports/comparative_report.md`
- `results/reports/comparative_results.csv`

Prediction files are saved specifically so the next metadata layer can consume them directly.

## Waste Metadata Generation Layer

This layer converts prediction CSVs into operational waste records with:

- `detection_id`
- class label
- confidence
- bounding box
- synthetic or joined coordinates
- `bin_id`
- estimated fill level
- estimated weight

Run it as part of the operational pipeline:

```bash
python scripts/run_operational_pipeline.py \
  --prediction-csv path/to/predictions.csv \
  --model-name yolov8n \
  --scenario-name trashnet_to_taco
```

Metadata outputs are written under `runtime/metadata/`.

## Confidence Routing Layer

This layer implements the routing logic from the architecture:

- High confidence -> direct blockchain commit
- Medium confidence -> pending queue
- Low confidence -> human review queue

Outputs are written under `runtime/queues/`:

- `direct_commit.csv`
- `pending_queue.csv`
- `human_review_queue.csv`
- `routed_metadata.csv`

## Route Optimization Layer

This layer includes:

- priority scoring with XGBoost or a local fallback
- CVRP route planning with OR-Tools
- OSRM adapter with haversine fallback when no live routing service is available

Outputs are written under `runtime/routes/`:

- `prioritized_bins.csv`
- `planned_routes.json`
- `route_summary.json`

## Blockchain Layer

The runnable default is a local append-only ledger backend that logs:

- `detection_logged`
- `collection_scheduled`
- `vehicle_dispatched`
- `waste_collected`
- `facility_received`
- `disposed_or_recycled`

These are stored under `runtime/ledger/local_ledger.jsonl`.

There is also a Fabric-ready backend interface stub so the local prototype can later be upgraded to a real Hyperledger Fabric deployment.

## API And Dashboard

Run the FastAPI backend:

```bash
python scripts/run_api.py
```

Run the Streamlit dashboard:

```bash
python scripts/run_dashboard.py
```

The API exposes local endpoints for:

- comparative experiment execution
- metadata generation
- confidence routing
- route planning
- end-to-end operational pipeline execution
- ledger inspection

## Kaggle

Kaggle training helpers live under `kaggle/`:

- `kaggle/comparative_training_notebook.ipynb`
- `kaggle/run_kaggle_pipeline.py`

## Notes

- TACO mapping is intentionally auditable.
- TACO crops from the same source image stay in the same split to reduce leakage.
- Detector exports and prediction CSVs are aligned with the later metadata generation layer.
- OSRM is optional for the local prototype.
- Hyperledger Fabric is represented as a local-ready interface plus stubbed backend, not a live network in this workspace.

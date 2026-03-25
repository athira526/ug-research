# Kaggle Notes

This folder is meant for running the heavier comparative experiments in a GPU notebook once the TrashNet and TACO data are available.

## Suggested approach

1. Upload the project folder or a zipped copy of it to Kaggle as a dataset.
2. Attach TrashNet and TACO as Kaggle datasets.
3. Open [comparative_training_notebook.ipynb](C:\Users\athir\Downloads\UG Research\UG Research Restart\kaggle\comparative_training_notebook.ipynb) in Kaggle or copy its cells into a Kaggle notebook.
4. If auto-detection misses your mounted paths, set them manually in the config cell.
5. Run the notebook.

The notebook calls:

```bash
python kaggle/run_kaggle_pipeline.py --project-root /kaggle/working/ug_research_restart ...
```

If you want to fetch TrashNet from Hugging Face instead of mounting a ready-made folder dataset, use:

```bash
python scripts/export_trashnet_from_hf.py --output-dir /kaggle/working/trashnet_export
```

## Important

- YOLO training is wired for local or Kaggle execution if `ultralytics` is available.
- EfficientDet-D0 is now wired into the comparative runner through the local custom trainer built around `effdet`.
- The generated prediction CSV files are intended to feed the next waste metadata generation layer.
- The notebook creates a zipped artifact bundle at `/kaggle/working/ug_research_restart/ug_research_results_bundle.zip`.

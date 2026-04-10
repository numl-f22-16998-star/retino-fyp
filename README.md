# Retinopathy Training Starter

This project trains a 5-class diabetic retinopathy classifier using transfer learning in PyTorch.

## What is implemented

- Patient-level split generation from folder-based labels
- EfficientNet training pipeline with validation each epoch
- ConvNeXt-Tiny alternative training config
- Patient-level k-fold training script
- Early stopping on validation macro F1
- Macro recall and per-class recall reporting
- Best-checkpoint save and restore
- Run report comparison utility

## Dataset layout

Expected in project root:

- 0_No_DR/
- 1_Mild/
- 2_Moderate/
- 3_Severe/
- 4_Proliferative_DR/

## Setup

1. Install dependencies:

   pip install -r requirements.txt

2. (Optional) Generate splits manually:

   python prepare_splits.py --data-root . --out-dir artifacts/splits --val-size 0.15 --test-size 0.15 --seed 42

3. Start training:

   python train.py --config configs/train.yaml

4. Train ConvNeXt-Tiny baseline:

   python train.py --config configs/train_convnext.yaml

5. Run 5-fold patient-level training:

   python train_kfold.py --config configs/train.yaml --folds 5

6. Compare report files between runs:

   python compare_reports.py artifacts/runs/exp1/report.json artifacts/runs/exp_convnext/report.json

## Google Colab GPU

If your local machine has no CUDA GPU, use Colab GPU runtime.

1. In Colab, set Runtime -> Change runtime type -> GPU.
2. Open and run `colab_train.ipynb` from top to bottom.
3. The notebook uses `configs/train_colab.yaml`.
4. Ensure dataset folders are present in the project root in Colab:

   - 0_No_DR/
   - 1_Mild/
   - 2_Moderate/
   - 3_Severe/
   - 4_Proliferative_DR/
5. Notebook auto-mounts Google Drive and saves each run to:

   /content/drive/MyDrive/Retino-FYP-Runs/run_YYYYMMDD_HHMMSS/

   This folder contains copied `exp_colab` outputs and `splits` for recovery.

If your Colab GPU memory is limited, reduce batch size in `configs/train_colab.yaml` (for example 16 -> 12).

## Key outputs

- artifacts/splits/train.csv, val.csv, test.csv
- artifacts/runs/exp1/checkpoints/best.pt
- artifacts/runs/exp1/history.json
- artifacts/runs/exp1/report.json
- artifacts/runs/exp_convnext/checkpoints/best.pt
- artifacts/runs/exp_convnext/report.json
- artifacts/runs/exp1/kfold/summary.json
- artifacts/runs/exp_colab/checkpoints/best.pt
- artifacts/runs/exp_colab/report.json

## Notes

- If split CSVs are missing, training script auto-generates them.
- Validation metric for early stopping is macro F1.
- Recall is tracked globally (macro recall) and per class (including severe classes).
- Use `compare_reports.py` to rank models by test macro F1 and inspect severe/proliferative recall.

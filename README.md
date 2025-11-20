# Advanced Time Series Forecasting with Deep Learning and Explainability

**Contents**
- `data_generator.py` - synthetic multivariate time series generator and loader example
- `model.py` - PyTorch implementations: LSTM-based sequence model and a simple Transformer encoder model
- `train.py` - training loop with checkpointing, logging, and example hyperparameters
- `evaluate.py` - evaluation scripts to compute RMSE, MAE, MAPE and produce prediction CSVs
- `explainability_shap.py` - example workflow to compute SHAP explainability for the trained model (uses a model wrapper)
- `requirements.txt` - Python dependencies
- `notebooks/` - suggested notebook-style walkthroughs in `.py` form for easy conversion to notebooks
- `examples/` - placeholder for saved checkpoints and example outputs
- `LICENSE` - MIT license text

## Overview
This project demonstrates building deep-learning models (LSTM and Transformer) for time series forecasting, training and evaluation, and post-hoc explainability using SHAP.

## Quick start
1. Create a virtual environment (recommended): `python -m venv venv && source venv/bin/activate` (Linux/macOS) or `venv\Scripts\activate` (Windows)
2. Install dependencies: `pip install -r requirements.txt`
3. Generate synthetic data: `python data_generator.py --out data/synth.csv --n-series 500 --seq-len 200`
4. Train: `python train.py --data data/synth.csv --model lstm --epochs 20 --save-dir examples/checkpoints`
5. Evaluate: `python evaluate.py --checkpoint examples/checkpoints/latest.pth --data data/synth.csv --out examples/predictions.csv`
6. Explain: `python explainability_shap.py --checkpoint examples/checkpoints/latest.pth --data data/synth.csv --out examples/shap_values.npy`

## Notes
- The repository is self-contained and uses synthetic data generator if you don't have a dataset.
- The code is structured for educational clarity and extensibility.
- If you want Colab notebooks, rename `.py` files in `notebooks/` to `.ipynb` via `jupytext` or copy code cells into a Colab notebook.
"""Example SHAP explainability workflow.

This wraps the PyTorch model into a function that accepts numpy arrays and returns predictions,
then uses KernelExplainer or DeepExplainer depending on model and availability.
NOTE: For large models/datasets, SHAP can be slow. Use sampling/aggregation.
"""
import argparse, joblib, numpy as np, pandas as pd
import torch
import shap
from model import LSTMForecaster, SimpleTransformerForecaster

class ModelWrapper:
    def __init__(self, pytorch_model):
        self.model = pytorch_model
        self.model.eval()
    def predict(self, X):
        # X: (n_samples, seq_len, input_size)
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32)
            out = self.model(x).squeeze().numpy()
        return out

def explain(args):
    df = pd.read_csv(args.data)
    scalers = joblib.load(args.scalers)
    scaler_X = scalers['scaler_X']; scaler_y = scalers['scaler_y']
    input_cols = ['target','feat_exog1','feat_exog2']
    df[input_cols] = scaler_X.transform(df[input_cols])
    # build dataset of windows for a subset
    windows = []
    for sid, g in df.groupby('series_id'):
        arr = g[input_cols].values
        # take only first window per series to limit runtime
        if len(arr) >= args.seq_len:
            windows.append(arr[:args.seq_len])
    X = np.stack(windows[:min(len(windows), args.max_samples)])
    # load model
    ck = torch.load(args.checkpoint, map_location='cpu')
    if args.model == 'lstm':
        model = LSTMForecaster(input_size=len(input_cols), hidden_size=args.hidden, num_layers=args.layers)
    else:
        model = SimpleTransformerForecaster(input_size=len(input_cols), d_model=args.hidden, num_layers=args.layers)
    model.load_state_dict(ck['model_state'])
    wrapper = ModelWrapper(model)
    # choose explainer
    try:
        explainer = shap.DeepExplainer(model, torch.tensor(X[:min(10, len(X))], dtype=torch.float32))
        shap_values = explainer.shap_values(torch.tensor(X, dtype=torch.float32))
    except Exception:
        # fallback to KernelExplainer (slower)
        f = lambda z: wrapper.predict(z)
        background = X[np.random.choice(len(X), size=min(50, len(X)), replace=False)]
        explainer = shap.KernelExplainer(f, background)
        shap_values = explainer.shap_values(X, nsamples=100)
    # save shap values
    np.save(args.out, shap_values)
    print("Saved shap values to", args.out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--scalers", default="examples/checkpoints/scalers.pkl")
    parser.add_argument("--model", choices=['lstm','transformer'], default='lstm')
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out", default="examples/shap_values.npy")
    parser.add_argument("--max-samples", type=int, default=200)
    args = parser.parse_args()
    explain(args)
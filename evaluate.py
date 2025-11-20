"""Evaluate saved model checkpoints and create prediction outputs."""
import argparse, os, joblib
import pandas as pd, numpy as np
import torch
from model import LSTMForecaster, SimpleTransformerForecaster
from sklearn.metrics import mean_squared_error, mean_absolute_error

def load_model(checkpoint, input_size, model_type='lstm', hidden=64, layers=2):
    ck = torch.load(checkpoint, map_location='cpu')
    if model_type == 'lstm':
        m = LSTMForecaster(input_size, hidden_size=hidden, num_layers=layers)
    else:
        m = SimpleTransformerForecaster(input_size, d_model=hidden, num_layers=layers)
    m.load_state_dict(ck['model_state'])
    m.eval()
    return m

def evaluate(args):
    df = pd.read_csv(args.data)
    scalers = joblib.load(os.path.join(os.path.dirname(args.checkpoint), 'scalers.pkl'))
    scaler_X = scalers['scaler_X']; scaler_y = scalers['scaler_y']
    input_cols = ['target','feat_exog1','feat_exog2']
    df[input_cols] = scaler_X.transform(df[input_cols])
    df['target_scaled'] = scaler_y.transform(df['target'].values.reshape(-1,1))
    # simple one-step rolling evaluation across series
    preds = []
    trues = []
    model = load_model(args.checkpoint, input_size=len(input_cols), model_type=args.model, hidden=args.hidden, layers=args.layers)
    for sid, g in df.groupby('series_id'):
        arr = g[input_cols].values
        for i in range(len(g) - args.seq_len):
            x = torch.tensor(arr[i:i+args.seq_len], dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                p = model(x).squeeze().numpy()
            preds.append(p)
            trues.append(g['target'].values[i+args.seq_len])
    preds = np.array(preds).reshape(-1,1)
    # inverse transform predictions
    preds_inv = scaler_y.inverse_transform(preds)
    trues = np.array(trues).reshape(-1,1)
    rmse = np.sqrt(mean_squared_error(trues, preds_inv))
    mae = mean_absolute_error(trues, preds_inv)
    print(f"RMSE: {rmse:.6f}, MAE: {mae:.6f}")
    out_df = pd.DataFrame({'pred': preds_inv.ravel(), 'true': trues.ravel()})
    out_df.to_csv(args.out or "examples/predictions.csv", index=False)
    print("Saved predictions to", args.out or "examples/predictions.csv")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", choices=['lstm','transformer'], default='lstm')
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    evaluate(args)
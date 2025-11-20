"""Training loop for time series forecasting models using PyTorch.

Example usage:
    python train.py --data data/synth.csv --model lstm --epochs 10
"""
import argparse, os, joblib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from model import LSTMForecaster, SimpleTransformerForecaster
from tqdm import tqdm

class TimeSeriesDataset(Dataset):
    def __init__(self, df, seq_len=48, input_cols=None, target_col='target'):
        self.seq_len = seq_len
        self.input_cols = input_cols or ['target', 'feat_exog1', 'feat_exog2']
        self.target_col = target_col
        self.series = []
        # group by series_id
        for sid, g in df.groupby('series_id'):
            arr = g[self.input_cols].values
            targ = g[self.target_col].values
            # sliding windows
            for i in range(len(g) - seq_len):
                self.series.append((arr[i:i+seq_len], targ[i+seq_len]))
    def __len__(self): return len(self.series)
    def __getitem__(self, idx):
        x,y = self.series[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

def train_loop(args):
    df = pd.read_csv(args.data)
    # simple scaler on inputs and single scalar target scaler
    input_cols = ['target','feat_exog1','feat_exog2']
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    # reshape for scaler fit
    X_flat = df[input_cols].values
    y_flat = df['target'].values.reshape(-1,1)
    scaler_X.fit(X_flat)
    scaler_y.fit(y_flat)
    joblib.dump({'scaler_X':scaler_X, 'scaler_y':scaler_y}, os.path.join(args.save_dir, 'scalers.pkl'))
    df[input_cols] = scaler_X.transform(df[input_cols])
    df['target'] = scaler_y.transform(df['target'].values.reshape(-1,1))
    ds = TimeSeriesDataset(df, seq_len=args.seq_len, input_cols=input_cols)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.model == 'lstm':
        model = LSTMForecaster(input_size=len(input_cols), hidden_size=args.hidden, num_layers=args.layers).to(device)
    else:
        model = SimpleTransformerForecaster(input_size=len(input_cols), d_model=args.hidden, num_layers=args.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()
    os.makedirs(args.save_dir, exist_ok=True)
    best_loss = float('inf')
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(dl, desc=f"Epoch {epoch+1}/{args.epochs}")
        running = 0.0
        for xb, yb in pbar:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb).squeeze()
            loss = loss_fn(pred, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            running += loss.item()
        avg = running / len(dl)
        print(f"Epoch {epoch+1} loss: {avg:.6f}")
        # checkpoint
        ckpt = {'model_state': model.state_dict(), 'args': vars(args)}
        torch.save(ckpt, os.path.join(args.save_dir, f"epoch_{epoch+1}.pth"))
        if avg < best_loss:
            best_loss = avg
            torch.save(ckpt, os.path.join(args.save_dir, "best.pth"))
    print("Training complete. Best loss:", best_loss)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", choices=['lstm','transformer'], default='lstm')
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--save-dir", default="examples/checkpoints")
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    train_loop(args)
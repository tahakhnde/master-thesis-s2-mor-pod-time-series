

import argparse
import json
import math
from time import time

import numpy as np
import torch
import torch.nn as nn


#  0. SCALING
class MinMaxScaler:
    def fit(self, a):                       # a : (T, number_of_modes)
        self.lo = a.min(axis=0)
        self.hi = a.max(axis=0)
        self.rng = np.where(self.hi - self.lo == 0, 1.0, self.hi - self.lo)
        return self

    def transform(self, a):
        return (a - self.lo) / self.rng

    def inverse_transform(self, s):
        return s * self.rng + self.lo


#  1. WINDOWING  

def create_windows(coeffs, delay):
    number_of_modes, T = coeffs.shape
    n = 1 + T - 2 * delay
    X = np.zeros((n, delay, number_of_modes), dtype=np.float32)
    Y = np.zeros((n, delay, number_of_modes), dtype=np.float32)
    for i in range(n):
        X[i] = coeffs[:, i:i + delay].T
        Y[i] = coeffs[:, i + delay:i + 2 * delay].T
    return X, Y


#  2. THE NETWORK
class LSTM(nn.Module):

    def __init__(self, number_of_modes, units, skips=(), n_out=5):
        super().__init__()
        self.units = list(units)
        self.skips = [tuple(s) for s in skips]

        widths = [number_of_modes] + self.units          
        self.layers = nn.ModuleList(
            nn.LSTM(widths[k], widths[k + 1], batch_first=True)
            for k in range(len(self.units))
        )

        # one dense projection per skip edge
        self.proj = nn.ModuleDict({
            f"{p}_{t}": nn.Linear(widths[p], widths[t], bias=False)
            for (p, t) in self.skips
        })

        # constant output layer: LSTM(5), no activation after it, because the
        # POD coefficients are signed and ReLU would clip every negative value
        self.head = nn.LSTM(widths[-1], n_out, batch_first=True)

    def forward(self, x):                       
        z = [x]                                   
        for k, layer in enumerate(self.layers, start=1):
            h, _ = layer(z[k - 1])
            incoming = [self.proj[f"{p}_{t}"](z[p])
                        for (p, t) in self.skips if t == k]
            if incoming:
                h = torch.relu(h + sum(incoming))
            z.append(h)
        out, _ = self.head(z[-1])
        return out                                


def build_model(arch, number_of_modes, units=64, layers=1):
    if arch == "nas":
        return LSTM(number_of_modes, [80, 96],
                           skips=[(0, 1), (0, 2), (1, 2)],
                           n_out=number_of_modes), "NAS-POD-LSTM (80-96-5 + skips)"
    if arch == "plain":
        return LSTM(number_of_modes, [units] * layers,
                           n_out=number_of_modes), f"LSTM-{units} x{layers}"
    u, l = arch.split("-")
    u, l = int(u), int(l)
    return LSTM(number_of_modes, [u] * l, n_out=number_of_modes), f"LSTM-{u} x{l}"


#  3. TRAINING

def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def train(model, X, Y, epochs=100, batch_size=64, lr=1e-3,
          val_frac=0.2, seed=0, verbose=25):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    n_val = int(round(val_frac * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    Xtr = torch.from_numpy(X[tr_idx]); Ytr = torch.from_numpy(Y[tr_idx])
    Xva = torch.from_numpy(X[val_idx]); Yva = torch.from_numpy(Y[val_idx])

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    hist = {"train_mse": [], "val_mse": [], "val_r2": []}
    best_r2, best_state = -np.inf, None

    print(f"  examples: {len(tr_idx)} train / {len(val_idx)} val"
          f" trainable parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.from_numpy(rng.permutation(len(tr_idx)))
        running = 0.0
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
          
          
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            pv = model(Xva)
            val_mse = loss_fn(pv, Yva).item()
            val_r2 = r2_score(Yva.numpy(), pv.numpy())

        hist["train_mse"].append(running / len(tr_idx))
        hist["val_mse"].append(val_mse)
        hist["val_r2"].append(val_r2)

    
        if val_r2 > best_r2:
            best_r2 = val_r2
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose and (ep % verbose == 0 or ep == 1):
            print(f"    epoch {ep:4d}   train MSE {hist['train_mse'][-1]:.5f}"
                  f"   val MSE {val_mse:.5f}   val R2 {val_r2:.4f}")

    model.load_state_dict(best_state)
    print(f"  best validation R2 = {best_r2:.4f}  (weights restored)")
    return hist, best_r2


#  4. NON-AUTOREGRESSIVE BLOCK FORECAST
@torch.no_grad()
def block_forecast(model, coeffs, delay, scaler):
    model.eval()
    number_of_modes, T = coeffs.shape
    scaled = scaler.transform(coeffs.T).astype(np.float32)  

    n_iter = int(math.ceil(T / delay))            
    inputs = np.stack([scaled[(i - 1) * delay:i * delay]
                       for i in range(1, n_iter)])
    preds = model(torch.from_numpy(inputs)).numpy()

    out = scaled.copy()                           
    for i in range(1, n_iter):
        lo, hi = i * delay, min((i + 1) * delay, T)
        out[lo:hi] = preds[i - 1, :hi - lo]       
    return scaler.inverse_transform(out).T        # (number_of_modes, T), physical units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="nas")
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--delay", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="LSTM",
                    help="prefix for the saved .npy files")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data = np.load("True_Train.npy")        # (5, 427)
    test_data = np.load("True_Test.npy")          # (5, 1487)
    number_of_modes = train_data.shape[0]
    K = args.delay

    # scale on TRAIN only 
    scaler = MinMaxScaler().fit(train_data.T)
    s_train = scaler.transform(train_data.T).T    # (number_of_modes, 427)

    #  windows 
    X, Y = create_windows(s_train, K)
    print(f"  training pairs : X {X.shape}   Y {Y.shape}")

    # model
    model, name = build_model(args.arch, number_of_modes, args.units, args.layers)
    print(f"  architecture   : {name}\n")

    t0 = time()
    hist, best_val_r2 = train(model, X, Y,
                              epochs=args.epochs,
                              batch_size=args.batch_size,
                              lr=args.lr, seed=args.seed,
                              verbose=0 if args.quiet else 25)
    print(f"\n  Time taken for fit: {time() - t0:.1f} s")

    # forecasts
    pred_train = block_forecast(model, train_data, K, scaler)
    pred_test = block_forecast(model, test_data, K, scaler)

    np.save(f"LSTM_Train_Pred.npy", pred_train)
    np.save(f"LSTM_Test_Pred.npy", pred_test)
    np.save(f"LSTM_Train_Error.npy", np.abs(pred_train - train_data))
    np.save(f"LSTM_Test_Error.npy", np.abs(pred_test - test_data))
    np.save(f"LSTM_history.npy", hist, allow_pickle=True)
    torch.save(model.state_dict(), f"LSTM_model.pt")
    with open(f"LSTM_config.json", "w") as f:
        json.dump({**vars(args), "arch_name": name,
                   "val_r2": best_val_r2}, f, indent=2)

    # coefficient-space score, same slice as 02_fit_rkhs.py
    def score(true, pred):
        sl = slice(2 * K, (true.shape[1] // K) * K)
        tt, pp = true[:, sl], pred[:, sl]
        return (float(np.sqrt(np.mean((pp - tt) ** 2))), r2_score(tt, pp))

    rmse_tr, r2_tr = score(train_data, pred_train)
    rmse_te, r2_te = score(test_data, pred_test)
    print(f"\n  coefficient-space  TRAIN  RMSE = {rmse_tr:7.3f}   R2 = {r2_tr:.4f}")
    print(f"  coefficient-space  TEST   RMSE = {rmse_te:7.3f}   R2 = {r2_te:.4f}")


if __name__ == "__main__":
    main()

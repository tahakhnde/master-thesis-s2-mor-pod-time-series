
import importlib.util
import json
import math
from time import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

K = 8
N_SEEDS = 5
orig = importlib.import_module("04_fit_lstm")



#  SCALERS

#  z-score (Improved)    : subtract mean, divide by std  -> no range is implied,
#                      pairs with an unbounded linear output.
class Z_Score:
    def fit(self, a):                        # a : (T, n_modes)
        self.mu, self.sd = a.mean(0), a.std(0)
        return self

    def transform(self, a):
        return (a - self.mu) / self.sd

    def inverse_transform(self, s):
        return s * self.sd + self.mu


class ImprovedLSTM(nn.Module):
    def __init__(self, n_modes, units=(80, 96), bounded=False, linear_skip=False,
                 ridge_init=None):
        super().__init__()
        widths = [n_modes] + list(units)
        self.encoder = nn.ModuleList(
            nn.LSTM(widths[i], widths[i + 1], batch_first=True)
            for i in range(len(units)))
        self.head = nn.Linear(widths[-1], K * n_modes)
        self.bounded = bounded
        self.skip = nn.Linear(K * n_modes, K * n_modes) if linear_skip else None
        self.n = n_modes
        if ridge_init is not None:
            # Start from the linear forecast: shortcut = ridge solution,
            # LSTM head = 0.  Training then only learns the CORRECTION.
            W, b = ridge_init
            with torch.no_grad():
                self.skip.weight.copy_(torch.from_numpy(W))
                self.skip.bias.copy_(torch.from_numpy(b))
                self.head.weight.zero_()
                self.head.bias.zero_()

    def forward(self, x):                                
        z = x
        for layer in self.encoder:
            z, _ = layer(z)
        output = self.head(z[:, -1, :])                       # final state only
        if self.bounded:
            ouputt = torch.tanh(output)
        if self.skip is not None:
            ouputt = output + self.skip(x.reshape(x.shape[0], -1))
        return output.reshape(-1, K, self.n)              


def ridge_weights(X, Y, alpha):
    r = Ridge(alpha=alpha).fit(X.reshape(len(X), -1), Y.reshape(len(Y), -1))
    return r.coef_.astype(np.float32), r.intercept_.astype(np.float32)


def choose_alpha(X, Y, n_val=52):
    gap = 2 * K - 1
    tr_end = len(X) - n_val - gap
    Xf, Yf = X.reshape(len(X), -1), Y.reshape(len(Y), -1)
    return min([0.01, 0.1, 1, 10, 100],
               key=lambda a: np.mean((Ridge(alpha=a).fit(Xf[:tr_end], Yf[:tr_end])
                                      .predict(Xf[-n_val:]) - Yf[-n_val:]) ** 2))


#  TRAINING PROTOCOLS

def r2_pooled(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def fit(model, X, Y, epochs, lr, wd, batch, clip, seed, Xv=None, Yv=None,
         patience=None, select="r2"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.MSELoss()
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    best, best_ep, best_state, wait = -np.inf, epochs, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(X))
        for b in range(0, len(order), batch):
            idx = torch.from_numpy(order[b:b + batch])
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), Yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if Xv is None:
            continue
        model.eval()
        with torch.no_grad():
            pv = model(torch.from_numpy(Xv)).numpy()
        score = r2_pooled(Yv, pv) if select == "r2" else -np.mean((Yv - pv) ** 2)
        if score > best:
            best, best_ep, wait = score, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if patience and wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_ep, best


def train_random(make, X, Y, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    nv = int(round(0.2 * len(X)))
    va, tr = perm[:nv], perm[nv:]
    model = make(X[tr], Y[tr])
    fit(model, X[tr], Y[tr], epochs=100, lr=1e-3, wd=0.0, batch=64, clip=5.0,
         seed=seed, Xv=X[va], Yv=Y[va])
    return model


def train_blocked(make, X, Y, seed, n_val=52, max_ep=400, patience=40):
    gap = 2 * K - 1                                   # windows overlapping val
    tr_end = len(X) - n_val - gap
    model = make(X[:tr_end], Y[:tr_end])
    best_ep, _ = fit(model, X[:tr_end], Y[:tr_end], epochs=max_ep, lr=1e-3,
                      wd=1e-4, batch=32, clip=1.0, seed=seed,
                      Xv=X[-n_val:], Yv=Y[-n_val:], patience=patience, select="mse")
    final = make(X, Y)                                # refit on everything
    fit(final, X, Y, epochs=best_ep, lr=1e-3, wd=1e-4, batch=32, clip=1.0, seed=seed)
    return final, best_ep


#  NON-AUTOREGRESSIVE BLOCK FORECAST  
def block_forecast(predict, coeffs, scaler):
    n_modes, T = coeffs.shape
    s = scaler.transform(coeffs.T).astype(np.float32)          # (T, n)
    n_iter = int(math.ceil(T / K))
    inp = np.stack([s[(i - 1) * K:i * K] for i in range(1, n_iter)])
    pred = predict(inp)                                        # (B, 8, n)
    out = s.copy()
    for i in range(1, n_iter):
        lo, hi = i * K, min((i + 1) * K, T)
        out[lo:hi] = pred[i - 1, :hi - lo]
    return scaler.inverse_transform(out).T


def torch_predict(model):
    def f(inp):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(inp)).numpy()
    return f


#  SCORING  

def score(true, pred):
    sl = slice(2 * K, (true.shape[1] // K) * K)
    y, p = true[:, sl], pred[:, sl]
    per_mode = [1 - np.sum((y[j] - p[j]) ** 2) / np.sum((y[j] - y[j].mean()) ** 2)
                for j in range(y.shape[0])]
    lead = []
    for w in range(K):
        idx = np.arange(K + w, true.shape[1], K)
        idx = idx[(idx >= sl.start) & (idx < sl.stop)]
        lead.append(float(np.sqrt(np.mean((true[:, idx] - pred[:, idx]) ** 2))))
    return {"rmse": float(np.sqrt(np.mean((p - y) ** 2))),
            "r2_pooled": r2_pooled(y, p),
            "r2_mode_avg": float(np.mean(per_mode)),
            "r2_per_mode": [float(v) for v in per_mode],
            "rmse_by_lead": lead}


def main():
    tr = np.load("True_Train.npy")
    te = np.load("True_Test.npy")
    n = tr.shape[0]
    results, preds = {}, {}

    mm = orig.MinMaxScaler().fit(tr.T)
    zs = Z_Score().fit(tr.T)
    X_mm, Y_mm = orig.create_windows(mm.transform(tr.T).T, K)
    X_zs, Y_zs = orig.create_windows(zs.transform(tr.T).T, K)

    def record(name, label, pred_test, pred_train=None, extra=None):
        r = score(te, pred_test)
        r["label"] = label
        if pred_train is not None:
            r["train"] = score(tr, pred_train)
        if extra:
            r.update(extra)
        results[name], preds[name] = r, pred_test
        np.save(f"{name}_Test_Pred.npy", pred_test)
        print(f"  {label:<56} R2 {r['r2_pooled']:.4f}            "
              f"mode-avg {r['r2_mode_avg']:.4f}            RMSE {r['rmse']:7.2f}")
        
    t0 = time()
    alpha = choose_alpha(X_zs, Y_zs)

    def run_step(name, label, fit_one, scaler, ensemble_train=False):
        """Train one step with N_SEEDS seeds; report mean ± sd of single seeds."""
        te_preds, tr_preds, r2s, r2avg, extra = [], [], [], [], {}
        for sd in range(N_SEEDS):
            predict, info = fit_one(sd)
            p = block_forecast(predict, te, scaler)
            sc = score(te, p)
            te_preds.append(p); r2s.append(sc["r2_pooled"]); r2avg.append(sc["r2_mode_avg"])
            if ensemble_train:
                tr_preds.append(block_forecast(predict, tr, scaler))
            extra.update(info)
        mean_pred = np.mean(te_preds, 0)
        r = score(te, te_preds[0])                       # placeholder structure
        r.update({"label": label, "r2_pooled": float(np.mean(r2s)), "r2_pooled_sd": float(np.std(r2s)),
                  "r2_mode_avg": float(np.mean(r2avg)), "r2_mode_avg_sd": float(np.std(r2avg)),
                  "rmse": float(np.mean([score(te, q)["rmse"] for q in te_preds])), **extra})
        results[name] = r
        np.save(f"{name}_Test_Pred.npy", te_preds[0])
        print(f"  {label:<56} R2 {r['r2_pooled']:.4f} ± {r['r2_pooled_sd']:.4f}   "
              f"mode-avg {r['r2_mode_avg']:.4f} ± {r['r2_mode_avg_sd']:.4f}   RMSE {r['rmse']:7.2f}")
        return te_preds, tr_preds

    # Step 0: the original, unchanged
    def fit0(sd):
        torch.manual_seed(sd); np.random.seed(sd)
        m, _ = orig.build_model("nas", n)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            orig.train(m, X_mm, Y_mm, epochs=100, batch_size=64, lr=1e-3, seed=sd, verbose=0)
        return (lambda inp, m=m: torch_predict(m)(inp)), {}
    run_step("LADDER_step0", "Step 0  original (time-aligned, LSTM(5) head)", fit0, mm)

    # Step 1: encoder-decoder, still bounded & min-max 
    def fit1(sd):
        m = train_random(lambda X, Y: ImprovedLSTM(n, (80, 96), bounded=True), X_mm, Y_mm, sd)
        return torch_predict(m), {}
    run_step("LADDER_step1", "Step 1  + encoder-decoder (sees all 8 weeks)", fit1, mm)

    # Step 2: unbounded output, z-score 
    def fit2(sd):
        m = train_random(lambda X, Y: ImprovedLSTM(n, (80, 96)), X_zs, Y_zs, sd)
        return torch_predict(m), {}
    run_step("LADDER_step2", "Step 2  + unbounded linear output, z-score", fit2, zs)

    # Step 3: linear shortcut started at the ridge solution 
    def fit3(sd):
        m = train_random(lambda X, Y: ImprovedLSTM(n, (80, 96), linear_skip=True,
                                               ridge_init=ridge_weights(X, Y, alpha)),
                         X_zs, Y_zs, sd)
        return torch_predict(m), {}
    run_step("LADDER_step3", "Step 3  + linear shortcut (ridge start, LSTM corrects)", fit3, zs)

    # Step 4: right-sized, regularised, blocked validation, refit 
    make4 = lambda X, Y: ImprovedLSTM(n, (32,), linear_skip=True,
                                  ridge_init=ridge_weights(X, Y, alpha))
    def fit4(sd):
        m, ep = train_blocked(make4, X_zs, Y_zs, sd)
        return torch_predict(m), {"epochs": ep, "params": sum(p.numel() for p in m.parameters())}
    seed_te, seed_tr = run_step("LADDER_step4",
                                "Step 4  + small model, weight decay, time-ordered val",
                                fit4, zs, ensemble_train=True)

    #  Step 5: average the step-4 seed models
    p5_te, p5_tr = np.mean(seed_te, 0), np.mean(seed_tr, 0)
    record("LADDER_step5", f"Step 5  + average of the {N_SEEDS} seed models  (= Improved LSTM)",
           p5_te, p5_tr)
    np.save("Improved_Test_Pred.npy", p5_te)
    np.save("Improved_Train_Pred.npy", p5_tr)

    # Reference: ridge regression on the flattened window 
    W, b = ridge_weights(X_zs, Y_zs, alpha)
    ridge_pred = lambda inp: (inp.reshape(len(inp), -1) @ W.T + b).reshape(-1, K, n).astype(np.float32)
    record("RIDGE", f"Ridge   linear regression on 40 inputs (alpha={alpha})",
           block_forecast(ridge_pred, te, zs), block_forecast(ridge_pred, tr, zs))

    print(f"\n  Step 4 model: {results['LADDER_step4']['params']:,} parameters "
          f"(original: 106,812)")
    print(f"  Total time: {time() - t0:.0f} s")

    with open("ladder_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()

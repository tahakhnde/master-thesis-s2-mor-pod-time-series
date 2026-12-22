
import json
import os

import numpy as np

K = 8
lattitude, longitude = slice(80, 100), slice(200, 250)
evaluation = slice(1318, 1486)                     


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def metrics(true, pred):
    sl = slice(2 * K, (true.shape[1] // K) * K)
    y, p = true[:, sl], pred[:, sl]
    pm = [r2(y[j], p[j]) for j in range(y.shape[0])]
    lead = []
    for w in range(K):
        idx = np.arange(K + w, true.shape[1], K)
        idx = idx[(idx >= sl.start) & (idx < sl.stop)]
        lead.append(float(np.sqrt(np.mean((true[:, idx] - pred[:, idx]) ** 2))))
    return dict(rmse=float(np.sqrt(np.mean((y - p) ** 2))), r2=r2(y, p),
                r2_avg=float(np.mean(pm)), per_mode=pm, lead=lead)


def climatology_calc(a, period=52):
    out = np.zeros_like(a)
    woy = np.arange(a.shape[1]) % period
    for w in range(period):
        idx = woy == w
        out[:, idx] = a[:, idx].mean(1, keepdims=True)
    return out


def reconstruction(coeffs, phi, mean, mask):
    flat = mean + (phi @ coeffs).T
    f = np.zeros((flat.shape[0], mask.size), dtype=np.float32)
    f[:, mask.ravel()] = flat
    return f.reshape(flat.shape[0], *mask.shape)


def main():
    tr, te = np.load("True_Train.npy"), np.load("True_Test.npy")

    models = [("POD-RKHS", "RKHS"), ("POD-LSTM original", "LSTM"),
              ("POD-LSTM Improved", "Improved"), ("Ridge (linear)", "RIDGE")]
    P_te, P_tr = {}, {}
    for label, tag in models:
        if os.path.exists(f"{tag}_Test_Pred.npy"):
            P_te[label] = np.load(f"{tag}_Test_Pred.npy")
            if os.path.exists(f"{tag}_Train_Pred.npy"):
                P_tr[label] = np.load(f"{tag}_Train_Pred.npy")
    P_te["climatology"] = climatology_calc(te)
    names = list(P_te)


    #  A. ladder
    if os.path.exists("ladder_results.json"):
        L = json.load(open("ladder_results.json"))
        print(f"  {'':<56}{'R2 pooled':>17}{'R2 mode-avg':>19}{'RMSE':>9}")
        prev = None
        for k in [f"LADDER_step{i}" for i in range(6)] + ["RIDGE"]:
            if k not in L:
                continue
            r = L[k]
            sd1 = f" ± {r['r2_pooled_sd']:.3f}" if "r2_pooled_sd" in r else " " * 8
            sd2 = f" ± {r['r2_mode_avg_sd']:.3f}" if "r2_mode_avg_sd" in r else " " * 8
            d = "" if prev is None or k == "RIDGE" else f"  ({r['r2_mode_avg'] - prev:+.3f})"
            print(f"  {r['label']:<56}{r['r2_pooled']:>9.4f}{sd1}{r['r2_mode_avg']:>11.4f}{sd2}"
                  f"{r['rmse']:>9.2f}{d}")
            if k != "RIDGE":
                prev = r["r2_mode_avg"]

    
    M = {k: metrics(te, v) for k, v in P_te.items()}
    print("\nHEAD-TO-HEAD (coefficient space)")
    print(f"  {'model':<22}{'train RMSE':>11}{'train R2':>10}{'test RMSE':>11}"
          f"{'test R2':>9}{'test R2 mode-avg':>18}")
    for k in names:
        t = metrics(tr, P_tr[k]) if k in P_tr else None
        trs = f"{t['rmse']:>11.2f}{t['r2']:>10.4f}" if t else f"{'—':>11}{'—':>10}"
        print(f"  {k:<22}{trs}{M[k]['rmse']:>11.2f}{M[k]['r2']:>9.4f}{M[k]['r2_avg']:>18.4f}")

    # per mode 
    print("\nTEST R2 PER MODE")
    print(f"  {'model':<22}" + "".join(f"{'mode ' + str(j + 1):>10}" for j in range(te.shape[0])))
    for k in names:
        print(f"  {k:<22}" + "".join(f"{v:>10.4f}" for v in M[k]["per_mode"]))

    # by lead 
    print("\nTEST RMSE BY FORECAST WEEK (coefficient units)")
    print(f"  {'model':<22}" + "".join(f"{'wk' + str(w + 1):>9}" for w in range(K)))
    for k in names:
        print(f"  {k:<22}" + "".join(f"{v:>9.2f}" for v in M[k]["lead"]))

    #  Eastern Pacific, deg C 
    need = ["POD_Modes.npy", "train_mean.npy", "ocean_mask.npy"]
    if all(os.path.exists(f) for f in need):
        phi, mean, mask = (np.load(f) for f in need)
        f_true = reconstruction(te[:, evaluation], phi, mean, mask)[:, lattitude, longitude]
        print("\n  EASTERN PACIFIC RMSE (deg C), 5 Apr 2015 - 24 Jun 2018")
        print(f"  {'model':<22}{'overall':>9}" + "".join(f"{'wk' + str(w + 1):>7}" for w in range(K)))
        for k in names:
            f_p = reconstruction(P_te[k][:, evaluation], phi, mean, mask)[:, lattitude, longitude]
            row = []
            for w in range(K):
                idx = np.arange(K + w, te.shape[1], K)
                idx = idx[(idx >= evaluation.start) & (idx < evaluation.stop)] - evaluation.start
                row.append(np.sqrt(np.mean((f_true[idx] - f_p[idx]) ** 2)))
            print(f"  {k:<22}{np.sqrt(np.mean((f_true - f_p) ** 2)):>9.3f}"
                  + "".join(f"{v:>7.2f}" for v in row))

    if "POD-RKHS" in M and "POD-LSTM Improved" in M:
        a, b = M["POD-RKHS"], M["POD-LSTM Improved"]
        print("\nSUMMARY")
        print(f"    test RMSE   RKHS {a['rmse']:.2f}   Improved LSTM {b['rmse']:.2f}   "
              f"ratio {b['rmse'] / a['rmse']:.2f}x")
        print(f"    test R2     RKHS {a['r2_avg']:.4f}   Improved LSTM {b['r2_avg']:.4f}   (mode-averaged)")

if __name__ == "__main__":
    main()

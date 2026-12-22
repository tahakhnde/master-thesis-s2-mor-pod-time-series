# POD-RKHS vs POD-LSTM — Sea-Surface-Temperature Forecasting

Reduced-order forecasting of NOAA Optimum Interpolation sea-surface temperature.
The field is compressed with Proper Orthogonal Decomposition (POD) to five
coefficients, and these are forecast by two methods — a kernel method (POD-RKHS)
and a recurrent network (POD-LSTM) — which are then compared, including an improved
LSTM built with an ablation ladder and a linear-regression baseline.

---

## 1. Requirements

- **Python 3.9 or newer**
- The packages listed in `requirements.txt`:
  `numpy`, `scipy`, `torch`, `scikit-learn`, `matplotlib`, `autograd`, `netCDF4`

A GPU is **not** required; everything runs on a normal CPU (the full ablation
ladder takes roughly 5–8 minutes).

> Note: `netCDF4` is only needed by `01_pod.py` to read the raw NOAA `.nc` data
> files. If `01_pod.py` uses a different reader (for example `xarray`), install
> that instead — check the `import` lines at the top of `01_pod.py`.

---

## 2. Create and activate a virtual environment

A virtual environment keeps these packages separate from the rest of your system.

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**
```bat
python -m venv venv
venv\Scripts\activate.bat
```

Once activated, your prompt shows `(venv)`. To leave the environment later, run
`deactivate`.

---

## 3. Install the dependencies

With the environment active:
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you do not have the `requirements.txt` file, install directly:
```bash
python -m pip install numpy scipy torch scikit-learn matplotlib autograd netCDF4
```

---

## 4. Get the data

Download the three NOAA Optimum Interpolation SST V2 (weekly) files from
`https://psl.noaa.gov` and place them in the project folder (same folder as the
scripts):

- `sst.wkmean.1981-1989.nc`   (temperatures, 1981–1989)
- `sst.wkmean.1990-present.nc` (temperatures, 1990 onward)
- `lsmask.nc`                  (land–sea mask)

> If your copies have different file names, update the names near the top of
> `01_pod.py` to match.

---

## 5. Run the pipeline

Run the scripts **in order** from inside the project folder, with the virtual
environment active. Each script reads the files produced by the earlier ones, so
the order matters.

```bash
# Step 1 — POD: compress the field to 5 coefficients and save the basis
python 01_pod.py

# Step 2 — POD-RKHS: fit the kernel method and forecast
python 02_fit_rkhs.py

# Step 3 — (optional) reconstruct and evaluate the RKHS forecast
python 03_reconstruct_evaluate.py

# Step 4 — POD-LSTM: fit the original (NAS) network and forecast
python 04_fit_lstm.py

# Step 5 — fair POD-LSTM: the ablation ladder + ridge baseline
python 05_fit_lstm_improved.py


# Step 6 — compare POD-RKHS vs original vs fair POD-LSTM vs ridge
python 07_compare.py




---

## 6. Supporting files (do not run directly)

- `matrix_operations.py` — helper functions (distance and inner-product matrices).
- `kernel_functions.py` — the kernel definitions, including the 8-term kernel
  `kernel_anl3` used by the RKHS method.

These are imported by the other scripts and are not meant to be run on their own.



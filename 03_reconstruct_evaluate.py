

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

window_length= 8
lattitude= slice(80, 100)     
longitude= slice(200, 250)
evaluation_slice = slice(1318, 1486)  



def reconstruct(coeffs, phi, mean_train, ocean_mask):
    
    flattened = mean_train + np.transpose(phi @ coeffs)        # (T, N_ocean)
    T = flattened.shape[0]
    n_lat, n_lon = ocean_mask.shape
    fields = np.zeros((T, n_lat * n_lon), dtype=np.float32)
    fields[:, ocean_mask.flatten()] = flattened
    return fields.reshape(T, n_lat, n_lon)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))



if __name__ == '__main__':

    phi= np.load('POD_Modes.npy')
    mean_train = np.load('mean_train.npy')
    ocean_mask = np.load('ocean_mask.npy')
    lat= np.load('lat.npy')
    lon= np.load('longitude.npy')

    a_test  = np.load('True_Test.npy')                  # (5, 1487)
    a_pred  = np.load('RKHS_Test_Pred.npy')       # (5, 1487)

    # reconstruct 
    field_true = reconstruct(a_test, phi, mean_train, ocean_mask)
    field_pred = reconstruct(a_pred, phi, mean_train, ocean_mask)
    np.save('RKHS_Pred_Fields.npy', field_pred)

    #  baselines 
   
    field_pers = np.zeros_like(field_true)
    n_blocks = field_true.shape[0] // window_length
    for b in range(1, n_blocks + 1):
        t0, t1 = (b - 1) * window_length, b * window_length
        if t1 >= field_true.shape[0]:
            break
        end = min(t1 + window_length, field_true.shape[0])
        field_pers[t1:end] = field_true[t0:t0 + (end - t1)]

    # climatology: mean over all years for the same week-of-year
    field_clim = np.zeros_like(field_true)
    woy = np.arange(field_true.shape[0]) % 52
    for w in range(52):
        idx = np.where(woy == w)[0]
        field_clim[idx] = field_true[idx].mean(axis=0)

    # Table Eastern Pacific RMSE 
    t_true = field_true[evaluation_slice, lattitude, longitude]
    t_pred = field_pred[evaluation_slice, lattitude, longitude]
    t_pers = field_pers[evaluation_slice, lattitude, longitude]
    t_clim = field_clim[evaluation_slice, lattitude, longitude]

    print(f'  POD-RKHS (this run) : {rmse(t_true, t_pred):.3f}')

    #  week-within-window breakdown 
    print('\n  week-within-forecast-window RMSE (deg C):')
    header = '    week :' + ''.join(f'{w+1:>8d}' for w in range(window_length))
    row_p  = ' rmse deg C:'
    weekly = []
    for w in range(window_length):
        idx = np.arange(window_length + w, field_true.shape[0], window_length)
        idx = idx[(idx >= evaluation_slice.start) & (idx < evaluation_slice.stop)]
        v = rmse(field_true[idx][:, lattitude, longitude], field_pred[idx][:, lattitude, longitude])
        weekly.append(v)
        row_p += f'{v:>8.2f}'
    print(header); print(row_p)

    #  global RMSE
    om = ocean_mask[np.newaxis, :, :]
    g_true = field_true[evaluation_slice]; g_pred = field_pred[evaluation_slice]
    global_rmse = float(np.sqrt(((g_true - g_pred) ** 2 * om).sum() /
                                (om.sum() * g_true.shape[0])))
    print(f'\n  global ocean RMSE (same period) : {global_rmse:.3f} deg C')

    #  coefficient-space metrics 
    sl = slice(2 * window_length, n_blocks * window_length)
    tt, pp = a_test[:, sl], a_pred[:, sl]
    print(f'  coefficient RMSE = {rmse(tt, pp):.3f}   '
          f'R2 = {1 - np.sum((tt-pp)**2)/np.sum((tt-tt.mean())**2):.4f}')

    #  Figure field contours + RMSE map 
    wk = 1400
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    lv = np.arange(-10, 40, 2)
    for ax, fld, ttl in zip(axes,
                            [field_true[wk], field_pred[wk],
                             np.sqrt(((field_true[evaluation_slice] - field_pred[evaluation_slice])**2).mean(0))],
                            ['truth (rank-5 POD)', 'POD-RKHS forecast', 'mean RMSE map']):
        if 'RMSE' in ttl:
            im = ax.contourf(lon, lat, fld * ocean_mask, levels=np.linspace(0, 2, 11))
        else:
            im = ax.contourf(lon, lat, fld * ocean_mask, levels=lv)
        ax.set_title(ttl); ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        ax.set_ylim(-75, 75); plt.colorbar(im, ax=ax)
    fig.suptitle('Reconstructed SST fields ', fontweight='bold')
    fig.tight_layout(); fig.savefig('fig_fields.png', dpi=140); plt.close()

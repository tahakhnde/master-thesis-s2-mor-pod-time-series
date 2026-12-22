

import numpy as np
import netCDF4 as nc
import os

DATA = 'data'
NUMBER_MODES= 5      
TRAIN_N= 427    
TEST_N= 1487  


# 1. Load the raw weekly SST fields and the land/sea mask
def load_dataset():
    dataset_train = nc.Dataset('sst.wkmean.1981-1989.nc')
    dataset_test = nc.Dataset('sst.wkmean.1990-present.nc')
    dataset_mask = nc.Dataset('lsmask.nc')


    lattitude = np.array(dataset_train.variables['lat'][:])          
    longitude = np.array(dataset_train.variables['lon'][:])          

    temp_train = np.array(dataset_train.variables['sst'][:TRAIN_N])   
    temp_test  = np.array(dataset_test.variables['sst'][:TEST_N])    

    
    # lsmask stores 1 = ocean, 0 = land, shape (1, 180, 360)
    mask = np.array(dataset_mask.variables['mask'][:])[0]
    ocean_mask = np.asarray(mask, dtype='bool')

    dataset_train.close(); dataset_test.close(); dataset_mask.close()

    return temp_train, temp_test, ocean_mask, lattitude, longitude

# 2. Flatten + apply the mask

def flatten_und_mask(fields, ocean_mask):
    T = fields.shape[0]
    flat = fields.reshape(T, -1)                 # (T, 64800)
    return flat[:, ocean_mask.flatten()]         # (T, N_ocean)


# 3. POD
def calc_pod(train, NUMBER_MODES=NUMBER_MODES):
    # D_bar : time-mean of the TRAINING data only
    mean_train = np.mean(train, axis=0)             # (N_ocean,)

    S = (train - mean_train).T                      # (N_ocean, 427)

    print('\n  computing SVD of snapshot matrix', S.shape, '...')
    U, sigma, _ = np.linalg.svd(S, full_matrices=False)
  

    phi = U[:, :NUMBER_MODES]                                 # (N_ocean, 5)
   
    energy = sigma ** 2 / np.sum(sigma ** 2)
    cum    = np.cumsum(energy)
    print(f' singular values (top 5): {np.round(sigma[:5], 1)}')
    for r in [1, 2, 3, 4, 5]:
        print(f'energy captured by {r:2d} modes: {cum[r-1]*100:6.2f} %')

    return phi, mean_train, sigma, energy


def project(flat, phi, mean_train):
    return phi.T @ (flat - mean_train).T                 # (NUMBER_MODES, T)


if __name__ == '__main__':

    temp_train, temp_test, ocean_mask, lat, longitude = load_dataset()

    train = flatten_und_mask(temp_train, ocean_mask)   # (427,  N_ocean)
    test_flat  = flatten_und_mask(temp_test,  ocean_mask)   # (1487, N_ocean)
    print(f'masked train matrix: {train.shape}')
    print(f'masked test  matrix: {test_flat.shape}')

    phi, mean_train, sigma, energy = calc_pod(train)

    a_train = project(train, phi, mean_train)         # (5, 427)
    a_test  = project(test_flat,  phi, mean_train)         # (5, 1487)

    np.save('True_Train.npy',  a_train)
    np.save('True_Test.npy',   a_test)
    np.save('POD_Modes.npy',   phi)
    np.save('mean_train.npy',  mean_train)
    np.save('ocean_mask.npy',  ocean_mask)
    np.save('lat.npy', lat); np.save('longitude.npy', longitude)
    np.save('singular_values.npy', sigma)

    print(f'\ncoefficients  train {a_train.shape}   test {a_test.shape}')
  

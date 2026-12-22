

import autograd.numpy as np
np.random.seed(1)
from autograd import value_and_grad
import math
from time import time

from kernel_functions import kernels_dic


# helper functions

def sample_selection(data, size):
    indices = np.arange(data.shape[0])
    sample_indices = np.sort(np.random.choice(indices, size, replace=False))
    return sample_indices


def make_batches(data, batch_size, sample_proportion=0.5):
    if batch_size is False:
        data_batch = data
        batch_indices = np.arange(data.shape[0])
    elif 0 < batch_size <= 1:
        batch_size = int(data.shape[0] * batch_size)
        batch_indices = sample_selection(data, batch_size)
        data_batch = data[batch_indices]
    else:
        batch_indices = sample_selection(data, batch_size)
        data_batch = data[batch_indices]

    sample_size = math.ceil(data_batch.shape[0] * sample_proportion)
    sample_indices = sample_selection(data_batch, sample_size)

    return sample_indices, batch_indices


#  rho : the Kernel Flows loss 
def pi_matrix(sample_indices, dimension):
    pi = np.zeros(dimension)
    for i in range(dimension[0]):
        pi[i][sample_indices[i]] = 1
    return pi


def rho(parameters, matrix_data, Y_data, sample_indices,
        kernel_keyword="anl3", lambda_regularaizer=0.000001):
    kernel = kernels_dic[kernel_keyword]

    kernel_matrix = kernel(matrix_data, matrix_data, parameters)
    pi = pi_matrix(sample_indices, (sample_indices.shape[0], matrix_data.shape[0]))
    sample_matrix = np.matmul(pi, np.matmul(kernel_matrix, np.transpose(pi)))
    Y_sample = Y_data[sample_indices]

    lambda_term = lambda_regularaizer
    inverse_data   = np.linalg.inv(kernel_matrix + lambda_term * np.identity(kernel_matrix.shape[0]))
    inverse_sample = np.linalg.inv(sample_matrix + lambda_term * np.identity(sample_matrix.shape[0]))

    top    = np.tensordot(Y_sample, np.matmul(inverse_sample, Y_sample))
    bottom = np.tensordot(Y_data,   np.matmul(inverse_data,   Y_data))

    return 1 - top / bottom


def grad_kernel(parameters, X_data, Y_data, sample_indices,
                kernel_keyword="anl3", lambda_regularaizer=0.000001):
    grad_K = value_and_grad(rho)
    rho_value, gradient = grad_K(parameters, X_data, Y_data, sample_indices,
                                 kernel_keyword, lambda_regularaizer=lambda_regularaizer)
    return rho_value, gradient


#  Kernel Flows optimiser
class KernelFlowsCalc:

    def __init__(self, kernel_keyword, parameters):
        self.kernel_keyword = kernel_keyword
        self.parameters = np.copy(parameters)
        self.rho_values = []
        self.para_hist = []

    def get_parameters(self):
        return self.parameters

    def fit(self, X, Y, iterations, batch_size=False, optimizer="Nesterov",
            learning_rate=0.1, beta=0.9, show_it=100, lambda_regularaizer=0.000001,
            proportion=0.5):

        self.X_train = np.copy(X)
        self.Y_train = np.copy(Y)
        momentum = np.zeros(self.parameters.shape, dtype="float")
        sample_size = proportion

        for i in range(iterations):

            sample_indices, batch_indices = make_batches(
                X, batch_size, sample_proportion=sample_size)
            X_data = X[batch_indices]
            Y_data = Y[batch_indices]

            
            if optimizer == "Nesterov":
                rho_val, grad_mu = grad_kernel(
                    self.parameters - learning_rate * beta * momentum,
                    X_data, Y_data, sample_indices,
                    self.kernel_keyword, lambda_regularaizer=lambda_regularaizer)
            else:  
                rho_val, grad_mu = grad_kernel(
                    self.parameters, X_data, Y_data, sample_indices,
                    self.kernel_keyword, lambda_regularaizer=lambda_regularaizer)

            if rho_val > 1 or rho_val < 0:
                pass
            else:
                if optimizer == "Nesterov":
                    momentum = beta * momentum + grad_mu
                    self.parameters -= learning_rate * momentum
                else:
                    self.parameters -= learning_rate * grad_mu

            self.para_hist.append(np.copy(self.parameters))
            self.rho_values.append(rho_val)

            if i % show_it == 0:
                print(f'    iter {i:5d}   rho = {rho_val: .5f}')

        self.para_hist = np.array(self.para_hist)
        self.rho_values = np.array(self.rho_values)
        return self.parameters


#  TRAINING  
def fit_data_anl3(train_set, delay, lambda_regularaizer, reps=100):
    lenX = len(train_set[0, :])
    num_modes = train_set.shape[0]

    nparameters = 24
    normalize = np.amax(train_set[:, :])

    #  build the "past window -> future window" pairs
    #     X[i] = a(t..t+delay-1)  for all modes, flattened  -> 40 numbers
    #     Y[i] = a(t+delay..t+2delay-1)
    X = np.zeros((1 + lenX - 2 * delay, delay * num_modes))
    Y = np.zeros((1 + lenX - 2 * delay, delay * num_modes))
    for mode in range(train_set.shape[0]):
        for i in range(1 + lenX - 2 * delay):
            X[i, (mode * delay):(mode * delay + delay)] = train_set[mode, i:(i + delay)]
            Y[i, (mode * delay):(mode * delay + delay)] = train_set[mode, (i + delay):(i + 2 * delay)]

    X = X / normalize
    Y = Y / normalize
    print(f'  training pairs : X {X.shape}   Y {Y.shape}   (normalise = {normalize:.2f})')

    # learn the 24 kernel parameters with Kernel Flows 
    c = np.zeros(nparameters) + 1
    mu_1 = c
    kerneltype = "anl3"
    K = KernelFlowsCalc(kerneltype, mu_1)
    mu_pred = K.fit(X, Y, reps, optimizer="Nesterov", batch_size=100,
                    show_it=100, lambda_regularaizer=lambda_regularaizer)
    mu_1 = mu_pred

    # precompute the interpolant  
    kernel = kernels_dic[kerneltype]
    k_matrix = kernel(X, X, mu_1)
    k_matrix += lambda_regularaizer * np.identity(k_matrix.shape[0])
    A = np.matmul(np.linalg.inv(k_matrix), Y)

    return k_matrix, A, mu_1, normalize, X


#  FORECAST 
def test_fit_anl3(test_set, seed_data, train_X, delay, k_matrix, A, param, normalize):
    lenXt = len(test_set[0, :])
    num_modes = test_set.shape[0]

    n_steps = lenXt
    X_test = np.zeros((1, delay * num_modes))
    X_test[0, :] = test_set[:, :delay].reshape(1, -1)
    X_test = X_test / normalize

    arr = np.zeros((n_steps, num_modes))
    arr[:2 * delay, :] = seed_data[:, :2 * delay].T / normalize     # FIX

    kernel = kernels_dic["anl3"]

    X_test0 = X_test
    isteps = int(n_steps / delay) + 1
    for i in range(1, isteps):
        X_test1 = X_test0
        t_matrix = kernel(X_test1, train_X, param)      # K(x, X)
        prediction = np.matmul(t_matrix, A)             

        # Just using true data  
        X_test0 = (test_set[:, i * delay:(i + 1) * delay] / normalize).reshape(1, -1)

       

        for mode in range(num_modes):
            imin = i * delay
            imax = np.minimum((i + 1) * delay, n_steps)
            delaymin = imax - imin
            arr[imin:imax, mode] = np.array(
                prediction[0, (mode * delay):(mode * delay + delaymin)])

    predall = arr * normalize
    return predall.T


if __name__ == '__main__':

    train_set = np.load('True_Train.npy')
    test_set  = np.load('True_Test.npy')

   
    delay       = 8       
    lambda_regularaizer = 15.0    
    reps   = 1000    

    begin_time: float = time()
    k_matrix, A, param, normalize, train_X = fit_data_anl3(
        train_set, delay, lambda_regularaizer, reps)
    end_time = time()
    print(f'\nTime taken: {end_time - begin_time:.1f} s')

    #  predictions 
    predicted_train = test_fit_anl3(train_set, train_set, train_X, delay,
                                    k_matrix, A, param, normalize)
    np.save('RKHS_Train_Pred.npy', predicted_train)
    train_error = np.abs(predicted_train - train_set)
    np.save('RKHS_Train_Error.npy', train_error)

    predicted_test = test_fit_anl3(test_set, test_set, train_X, delay,
                                   k_matrix, A, param, normalize)
    np.save('RKHS_Test_Pred.npy', predicted_test)
    test_error = np.abs(predicted_test - test_set)
    np.save('RKHS_Test_Error.npy', test_error)         

    np.save('kernel_parameters.npy', param)

    #  quick coefficient-space score
    sl = slice(2 * delay, (len(test_set[0]) // delay) * delay)
    tt = test_set[:, sl]; pp = predicted_test[:, sl]
    rmse = float(np.sqrt(np.mean((pp - tt) ** 2)))
    r2   = float(1 - np.sum((tt - pp) ** 2) / np.sum((tt - tt.mean()) ** 2))
    print(f'\n  coefficient-space RMSE = {rmse:.3f}    R2 = {r2:.4f}')

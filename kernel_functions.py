"""
Copied from Maulik et al.
    github.com/Romit-Maulik/POD_RKHS  ->  NOAA/learning/kernel_functions.py

"""

import autograd.numpy as np
from matrix_operations import norm_matrix, inner_matrix


def kernel_anl3(matrix_1, matrix_2, parameters):
    i = 0

    matrix = norm_matrix(matrix_1, matrix_2)
    sigma = parameters[i + 0]
    K = np.exp(-matrix / (2 * sigma**2))
    K = K * (parameters[i + 1])**2
    i = i + 2

    c = (parameters[i])**2
    imatrix = inner_matrix(matrix_1, matrix_2)
    K = K + (parameters[i + 1])**2 * (imatrix + c) ** 2
    i = i + 2

    beta = parameters[i]
    gamma = (parameters[i + 1])**2
    K = K + (parameters[i + 2])**2 * (beta**2 + gamma * matrix)**(-1 / 2)
    i = i + 3

    alpha = parameters[i]
    beta = parameters[i + 1]
    K = K + (parameters[i + 2])**2 * (beta**2 + matrix)**(-alpha)
    i = i + 3

    sigma = parameters[i]
    K = K + (parameters[i + 1])**2 * 1 / (1 + matrix / sigma**2)
    i = i + 2

    alpha_0 = parameters[i]
    sigma_0 = parameters[i + 1]
    alpha_1 = parameters[i + 2]
    sigma_1 = parameters[i + 3]
    K = K + (parameters[i + 4])**2 * alpha_0 * np.maximum(0, 1 - matrix / (sigma_0)) \
          + alpha_1 * np.exp(-matrix / (2 * sigma_1**2))
    i = i + 5

    p = parameters[i]
    l = parameters[i + 1]
    sigma = parameters[i + 2]
    K = K + (parameters[i + 3])**2 * np.exp(-np.sin(matrix * np.pi / p)**2 / l**2) \
                                   * np.exp(-matrix / sigma**2)
    i = i + 4

    p = parameters[i]
    l = parameters[i + 1]
    K = K + (parameters[i + 2])**2 * np.exp(-np.sin(matrix * np.pi / p) / l**2)
    i = i + 3

    return K


kernels_dic = {"anl3": kernel_anl3}

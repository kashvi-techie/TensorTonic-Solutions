import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    v_arr = np.asarray(v)
    n = len(v_arr)

    # 1. Create an N x N matrix of zeros with the same dtype
    D = np.zeros((n, n), dtype=v_arr.dtype)

    # 2. Place each element v[k] at coordinate (k, k)
    idx = np.arange(n)
    D[idx, idx] = v_arr

    return D


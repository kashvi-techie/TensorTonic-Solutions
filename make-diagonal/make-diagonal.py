import numpy as np

def make_diagonal(v: list) -> np.ndarray:
    v_arr = np.asarray(v)
    n = len(v_arr)
    D = np.zeros((n, n), dtype=v_arr.dtype)
    idx = np.arange(n)
    D[idx, idx] = v_arr
    return D


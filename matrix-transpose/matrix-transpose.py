import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    arr=np.asarray(A)
    n,m=arr.shape;
    t=np.zeros((m,n),dtype=arr.dtype)
    for i in range(n):
        for j in range(m):
            t[j,i]=arr[i,j]
    return t
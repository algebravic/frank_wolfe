"""
Utilities for using numpy
"""

import numpy as np
INTS = (np.int8, np.int16, np.int32, np.int64, np.int)
FLOATS = (np.float16, np.float32, np.float64, np.float)

def check_array(arr, dims=None, name=None, types=None):

    if not isinstance(arr, np.ndarray):
        raise ValueError("{} must be a numpy array".format('input' if name is None else name))

    if types is not None and arr.dtype not in types:
        raise ValueError("{} must have one of the specified types".format('input' if name is None else name))

    if dims is not None and len(arr.shape) != dims:
        raise ValueError("{} must be of dimension {}".format('input' if name is None else name, dims))

    return arr.shape

def check_vector(vec, dim, name=None, types=None):

    idim = check_array(vec, dims=1, name=name, types=types)[0]
    if idim != dim:
        raise ValueError("{} must be a vector of dimension {}".format('input' if name is None else name, dim))
    
    

        
        

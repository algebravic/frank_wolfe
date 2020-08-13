"""
Utilities for using numpy
"""

import numpy as np
from typing import Union, Sequence, Type, Tuple

INTS = (np.int8, np.int16, np.int32, np.int64, np.int)
FLOATS = (np.float16, np.float32, np.float64, np.float)


def check_array(arr: np.ndarray,
                dims: Union[None, Tuple[int]] = None,
                name: Union[None, str] = None,
                types: Union[None, Sequence[Type]] = None) -> Tuple[int]:

    cname = 'input' if name is None else name

    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{cname} must be a numpy array")

    if types is not None and arr.dtype not in types:
        raise ValueError(f"{cname} must have one of the specified types")

    if dims is not None and len(arr.shape) != dims:
        raise ValueError(f"{cname} must be of dimension {dims}")

    return arr.shape


def check_vector(vec: np.ndarray, dim: int,
                 name: Union[None, str] = None,
                 types: Union[None, Sequence[Type]] = None):

    cname = 'input' if name is None else name

    idim = check_array(vec, dims=1, name=name, types=types)[0]
    if idim != dim:
        raise ValueError(f"{cname} must be a vector of dimension {dim}")

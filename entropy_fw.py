"""
Minimize binary entropy over an intersection of constraints
"""

from func import Function
from oracles import LinearMinimizationOracle, SeparableOracle
from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from augmented_fw import augmented_lagrangian_method
from entropy import BinaryEntropyFunction
from simplex import random_point_in_simplex

def minimize_entropy(lst, lambd=1.0, n_iters=100, trace=None, method_name='away', verbose=0, nsamples=10, rounds=1):
    """
    Given a list of minimization oracles, and a connection matrix, minimize binary entropy.
    """
    if not (isinstance(lst, list) and len(lst) > 0 and all(isinstance(_, LinearMinimizationOracle) for _ in lst)):
        raise ValueError("lmo must be a nonempty list of LinearMinimizationOracle")

    if len(set([_.degree for _ in lst])) != 1:
        raise ValueError("All degrees must be the same")

    small_degree = lst[0].degree
    
    lmo = SeparableOracle(lst)
    
    deg = lmo.degree

    entropy = BinaryEntropyFunction(deg) # allow all coordinates to participate

    # Find initial point -- an average of vertices from each

    lstl = len(lst) - 1

    pattern = np.zeros((lstl, lstl+1))
    pattern[:, 0] = -1
    pattern[:, 1:] = np.identity(lstl)

    umat, svec, vmat = np.linalg.svd(pattern)

    svecl = len(svec)

    mmat = np.kron(vmat[: svecl], np.identity(small_degree))

    projector = np.kron(vmat[svecl:], np.identity(small_degree))

    big_xvec = augmented_lagrangian_method(entropy, lmo, mmat,
                                           lambd=lambd,
                                           n_iters=n_iters,
                                           trace=trace,
                                           method_name=method_name,
                                           verbose=verbose,
                                           rounds=rounds,
                                           nsamples=nsamples)

    average = projector.T @ projector

    return average @ big_xvec




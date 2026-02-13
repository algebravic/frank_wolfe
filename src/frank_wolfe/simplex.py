"""
Random point in a simplex
"""

import numpy as np
from .oracles import LinearMinimizationOracle

def random_simplex(ndim):
    """
    Generate a uniform random point in the standard simplex
    """

    return np.diff(np.concatenate([[0.0], np.sort(np.random.random(ndim - 1)), [1.0]]))
    
def random_point_in_simplex(lmo, nsamples=10, verbose=0):
    """
    Find nsamples random atoms, and take a random convex combination of them
    """

    coeffs = random_simplex(nsamples)
    samples = np.array([lmo(np.random.randn(lmo.degree), verbose=verbose) for _ in range(nsamples)])
    return coeffs @ samples


"""
A convex hull oracle.
"""
import numpy as np
from .np_util import INTS, FLOATS, check_vector, check_array
from .oracles import LinearMinimizationOracle

class ConvexHullOracle(LinearMinimizationOracle):
    """
      The polytope is specified by an array of points.
      This optimizes over the convex hull of the point.
    """
    def __init__(self, points):

        mdim, ndim = check_array(points, dims=2, name='points', types=INTS + FLOATS)

        self._points = points.copy()
        super().__init__(mdim)

    def __call__(self, coeffs, verbose=0) -> np.ndarray:
        check_vector(coeffs, name="coeffs", dim=self._deg, types=INTS+FLOATS)
        
        pdcts = coeffs @ self._points
        ind = np.argmin(pdcts)
        return self._points[:, ind]
    
class SimplexOracle(LinearMinimizationOracle):
    """
      An oracle for the standard simplex.
    """

    def __init__(self, deg):

        super().__init__(deg + 1)

    def _call__(self, coeffs, verbose=0) -> np.ndarray:
        check_vector(coeffs, name="coeffs", dim=self._deg, types=INTS+FLOATS)
        vec = np.zeros(self._deg, dtype=float)
        vec[np.argmin(coeffs)] = 1.0
        return vec

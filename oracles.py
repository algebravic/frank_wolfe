"""
classes for Frank Wolfe
"""

from np_util import INTS, FLOATS, check_vector, check_array
import numpy as np

class LinearMinimizationOracle:

    def __init__(self, deg):

        self._deg = deg

    @property
    def degree(self):

        return self._deg

    def __call__(self, coeffs):
        raise NotImplementedError

class SeparableOracle(LinearMinimizationOracle):

    def __init__(self, lst):

        if not (isinstance(lst, list) and all(isinstance(_, LinearMinimizationOracle) for _ in lst)):
            raise ValueError("lmo must be a list of LinearMinimizationOracle")

        self._lst = lst
        super().__init__(sum(_.degree for _ in lst))
        self._inds = [0] + np.cumsum([_.degree for _ in lst]).tolist()

    def __call__(self, coeffs):

        check_vector(coeffs, name="coeffs", dim=self._deg, types=INTS+FLOATS)
        return np.concatenate([_(coeffs[self._inds[ind]: self._inds[ind]]) for ind, _ in enumerate(self._lst)])

class LinearProgrammingOracle(LinearMinimizationOracle):

    def __init__(self, amat, bvec, cmat=None, dvec=None, name=None, varname=None, boolean=False):
        """
        Ax <= b is the feasible region

        and

        Cx = d is optional.

        If no inequalities, then amat.shape = (0, n), bvec.shape = (0,)
        """

        mdim, ndim = check_array(amat, name="amat", dims=2, types=INTS+FLOATS)
        check_vector(bvec, name="bvec", dim=mdim, types=INTS+FLOATS)
        super().__init__(ndim)
        self._boolean = boolean
        self._stem = "var" if varname is None else varname

        if cmat is not None:
            mdim1, ndim1 = check_array(cmat, name="cmat", dims=2, types=INTS+FLOATS)
            check_vector(dvec, name="dvec", dim=mdim1, types=INTS+FLOATS)
            if ndim1 != ndim:
                raise ValueError("cmat not conformant with amat {} != {}".format(ndim1, ndim))

    def __call__(self, cvec, verbose=0):

        raise NotImplementedError
        
        

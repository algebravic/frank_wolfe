"""
Entropy Functions
"""
from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from func import Function

def entropy_term(xval):
    good = xval > 0.0
    return -(xval[good] * np.log(xval[good])).sum()

def binary_entropy(xval):

    if isinstance(xval, FLOATS):
        val = np.array(xval)
    else:
        check_array(xval, name='xval', dims=1, types=FLOATS)
        val = xval

    if (abs(val - 0.5) > 0.5).any():
        raise ValueError("xval not in [0,1]")
    
    return entropy_term(val) + entropy_term(1-val)

class BinaryEntropyFunction(Function):

    def __init__(self, deg, epsilon=1.0e-12):

        if not (isinstance(deg, INTS) and deg > 0):
            raise ValueError("deg must be a positive integer")

        if not (epsilon > 0 and epsilon < 0.5):
            raise ValueError("Epsilon must be in (0, 0.5)")

        self._epsilon = epsilon
        self._large = np.log(1/epsilon - 1)

        super().__init__(deg)

    def __call__(self, xvec, **extra):

        """
        The Separable function f(x) = sum_i^n H(x_i)
        where H(t) = t * log_2(t) + (1-t) * log_2(t)
        """

        check_vector(xvec, name="xvec", dim=self._deg, types=INTS+FLOATS)
        if not ((xvec >= -self._epsilon) & (xvec <=1 + self._epsilon)).all():
            raise ValueError("xvec must be in [0,1]^n, diff={}".format(abs(xvec - 0.5).max()))
        bad = (xvec <= 0) | (xvec >= 1)
        good = xvec[~bad]
        return (good * np.log(good) + (1-good) * np.log(1 - good)).sum() / np.log(2.0)

    def gradient(self, xvec, **extra):

        check_vector(xvec, name="xvec", dim=self._deg, types=INTS+FLOATS)
        if not ((xvec >= - self._epsilon) & (xvec <=1 + self._epsilon)).all():
            raise ValueError("xvec must be in [0,1]^n, diff={}".format(abs(xvec - 0.5).max()))

        bad = (xvec <= self._epsilon) | (xvec >= 1 - self._epsilon)
        val = np.zeros(self._deg)
        val[xvec>=1 - self._epsilon] = self._large
        val[xvec<= self._epsilon] = - self._large

        # D (x log(x)) = log(x) + 1
        # D (1-x) log(1-x) = (log(1-x) + 1) (-1)
        # D (x log (x) + (1-x) log(1-x)) = + log(x) + 1 - log(1-x) - 1 = - log(1/x - 1)

        val[~bad] = - np.log((1 / xvec[~bad]) - 1)

        return val / np.log(2.0)

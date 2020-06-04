"""
Entropy Functions
"""
from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from func import Function

def binary_entropy(xval):

    if not isinstance(xval, FLOATS):
        raise ValueError("xval must be a float")

    if not (xval >= 0 & xval <= 1):
        raise ValueError("xval not in [0,1]")

    if (xval == 0.0) or (xval == 1.0):
        return 0.0
    return xval * np.log(xval) + (1-xval) * np.log(1-xval)
    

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

def random_simplex(ndim):

    return np.diff(np.concatenate([[0.0], np.sort(np.random.random(ndim - 1)), [1.0]]))
    
def random_point_in_simplex(lmo, nsamples=10):

    coeffs = random_simplex(nsamples)
    samples = np.array([lmo(np.random.randn(lmo.degree)) for _ in range(nsamples)])
    return coeffs @ samples


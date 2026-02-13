"""
Entropy Functions
"""
import numpy as np
from scipy.optimize import minimize_scalar
from .np_util import check_array, check_vector, INTS, FLOATS
from .func import Function


def ent(xval, quad, lin):
    """Regularized entropy"""
    return (xval * np.log(xval) + (1-xval) * np.log(1-xval)
            + quad * xval ** 2 + lin * xval)


def ent_deriv(xval, quad, lin):
    """Derivative of Regularized entropy"""
    return - np.log(1 / xval - 1) + 2 * quad * xval + lin


def ent_second(xval, quad, lin):
    """Second derivative of Regularized entropy"""
    return 1 / (xval * (1-xval)) + 2 * quad


def ent_third(xval, quad, lin):
    """Third derivative of Regularized entropy"""
    return 1 / (1-xval) ** 2 - 1 / xval ** 2


def entropy_prox(quad, lin, maxiter=None, use_halley=True, full_output=False,
                 **opts):
    """
    Find arg min_{x in [0,1]} -H(x) + q * x**2 + l * x
    Here q > 0, and init, if supplied is in [0,1]
    """
    if not all(isinstance(_, FLOATS + INTS) for _ in [quad, lin]):
        raise ValueError("quad and lin must be floats")

    if quad < 0:
        raise ValueError("quad must be nonnegative")

    # Find the 0 of the derivative
    opts = dict(fprime=ent_second, full_output=full_output,
                disp=False, args=(quad, lin))
    if maxiter is not None:
        opts['maxiter'] = maxiter
    if use_halley:
        opts['fprime2'] = ent_third

    init = opts.get('init', 0.5)
    if init is not None and not (isinstance(init, FLOATS)
                                 and abs(init - 0.5) <= 0.5):
        raise ValueError("init must be a float in [0,1]")
    # root, results = newton(ent_deriv, 0.5 if init is None else init,
    #                        fprime=ent_second, full_output=True)
    res = minimize_scalar(ent, bounds=(0.0, 1.0), method='bounded',
                          args=(quad, lin))
    # res = newton(ent_deriv, init, **opts)
    if full_output:
        print("results={}".format(res))
    root = res.x
    return root, ent(root, quad, lin)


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
    """
      The binary entropy function.
    """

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
        if not ((xvec >= -self._epsilon) & (xvec <= 1 + self._epsilon)).all():
            raise ValueError("xvec must be in [0,1]^n, diff={}".format(
                abs(xvec - 0.5).max()))
        bad = (xvec <= 0) | (xvec >= 1)
        good = xvec[~bad]
        return ((good * np.log(good) + (1-good) * np.log(1 - good)).sum()
                / np.log(2.0))

    def gradient(self, xvec, **extra):

        check_vector(xvec, name="xvec", dim=self._deg, types=INTS+FLOATS)
        if not ((xvec >= - self._epsilon) & (xvec <= 1 + self._epsilon)).all():
            raise ValueError("xvec must be in [0,1]^n, diff={}".format(
                abs(xvec - 0.5).max()))

        bad = (xvec <= self._epsilon) | (xvec >= 1 - self._epsilon)
        val = np.zeros(self._deg)
        val[xvec >= 1 - self._epsilon] = self._large
        val[xvec <= self._epsilon] = - self._large

        # D (x log(x)) = log(x) + 1
        # D (1-x) log(1-x) = (log(1-x) + 1) (-1)
        # D (x log (x) + (1-x) log(1-x)) =
        #   + log(x) + 1 - log(1-x) - 1 = - log(1/x - 1)

        val[~bad] = - np.log((1 / xvec[~bad]) - 1)

        return val / np.log(2.0)

"""
Fully corrective Frank-Wolfe
"""

from frank_wolfe import FrankWolfe
import numpy as np
# from np_util import check_array, check_vector, INTS, FLOATS


def simplex_gradient_descent(func, atoms, coeffs, epsilon=1.0e-10):
    """
    func: a convex (?) function
    atoms: an n by m array representing m points
    coeffs: an m-vector giving convex coefficients

    Output: A sublist of the atoms, and convex coefficients

    """

    xvec = atoms @ coeffs
    grad = func.gradient(xvec)
    grads = grad @ atoms
    ndim, mdim = atoms.shape
    dvec = grads - grads.mean()

    if np.linalg.norm(dvec) <= epsilon:
        return atoms[:, :1], np.ones(1)

    good = dvec > 0
    eta = (coeffs[good] / dvec[good]).min()

    beta = coeffs - eta * dvec
    yvec = atoms @ beta

    if func(xvec) >= func(yvec):
        good = beta > 0
        return atoms[:, good], beta[good]
    else:
        gamma = func.line_search(xvec, yvec - xvec)
        return atoms, (1-gamma) * coeffs + gamma * beta


def simple_iterative_descent(func, atoms, coeffs):

    xvec = atoms @ coeffs
    grad = func.gradient(xvec)
    grads = grad @ atoms
    ndim, mdim = atoms.shape
    where = np.argmin(grads)
    vvec = atoms[:, where]
    gamma = func.line_search(xvec, vvec - xvec)
    ncoeffs = (1-gamma) * coeffs
    ncoeffs[where] += gamma
    return atoms, ncoeffs


class FullyCorrectiveFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, **args):

        super().__init__(func, lmo, **args)
        self._f_improv = np.inf

    def __call__(self, params={}, verbose=0):

        """In normal Frank-Wolfe we always choose an atom by minimizing
        the gradient over the atoms.  In fully corrective, we keep all
        of the previous atoms, and optimize f over their convex hull.
        In Combettes code, he does this optimization in two different
        ways:

        1) As in the away step FW: one chooses a vertex which has the
        minimum dot product over all of the active atoms, and then do
        a line search in the direction toward that point, Update the
        current point, and keep doing this until our improvement goes
        below some small threshold.

        2) Use the 'simplex gradient descent' algorithm of Braun,
        Pokutta, Tu and Wright in place of finding the minimum dot
        product over all previous atoms Our state has two lists of
        atoms: S -- the one from the away step version V:

        """
        pass

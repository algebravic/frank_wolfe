"""
Function Classes
"""

from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from scipy.optimize import minimize as smin

class Function:

    def __init__(self, deg):

        self._deg = deg

    @property
    def degree(self):
        return self._deg

    def __call__(self, xvec, params={}):
        raise NotImplementedError

    def gradient(self, xvec, params={}):
        raise NotImplementedError

    def line_search(self, xvec, svec, ub=1, params = {}):
        """
        Find arg min_{t in [0,1]} f(x + t(s-x))
        Use BFGS by default.

        from scipy documentation:
        scipy.optimize.minimize(fun, x0, args=(), method=None, jac=None, hess=None, hessp=None, bounds=None,
            constraints=(), tol=None, callback=None, options=None)

        If g(t) = f(x + t(s-x)), then g'(t) = (s-x) . grad f (x + t(s-x))
        """
        check_vector(xvec, name ="xvec", dim = self._dim, types=INTS+FLOATS)
        check_vector(svec, name ="svec", dim = self._dim, types=INTS+FLOATS)

        dvec = svec - xvec
        gfun = lambda _: self(xvec + _ * dvec, params=params)
        gderiv = lambda _: dvec @ self.gradient(xvec + _ * dvec, params=params)
        return smin(gfun, 0, method='BFGS', jac=gderiv, bounds = (0., ub))

class SeparableFunction(Function):
    """
    Given a list of objects of type Function, f[1], ..., f[m]
    create a separable function sum_i f[i](x[i]), where x[i] is a vector of length deg(f[i])
    """

    def __init__(self, lst):

        if not (isinstance(lst, list) and all(isinstance(_, Function) for _ in lst)):
            raise ValueError("Input must be list of functions")

        super().__init__(sum(_.degree for _ in lst))
        self._funs = lst.copy()
        self._inds = [0] + np.cumsum([_.degree for _ in lst]).tolist()

    def __call__(self, xvec, params={}):
        """
        Evaluate the function
        """
        check_vector(xvec, name='xvec', dim = self._deg, types=INTS+FLOATS)
        return sum([_(xvec[self._inds[ind]: self._inds[ind+1]], params=params) for ind, _ in enumerate(self._funs)])

    def gradient(self, xvec, params={}):

        check_vector(xvec, name='xvec', dim = self._deg, types=INTS+FLOATS)
        return np.concatenate([_.gradient(xvec[self._inds[ind]: self._inds[ind+1]], params=params) for ind, _ in enumerate(self._funs)])

class ProximalFunction(Function):

    def __init__(self, func, mat, lambd):

        if not isinstance(lambd, FLOATS):
            raise ValueError("multplier must be a float")
        self._lambda = lambd

        if not isinstance(func, Function):
            raise ValueError("func must be of class Function")

        mdim, ndim = check_array(mat, name="mat", dim=2, types=INTS+FLOATS)

        if ndim != func.degree:
            raise ValueError("Degree of function incompatible with matrix")

        super().__init__(ndim)
        self._mat = mat.copy()
        self._func = func

    def __call__(self, xvec, params={}):
        check_vector(xvec, name='xvec', dim = self._deg, types=INTS+FLOATS)
        proj = self._mat @ xvec
        if 'yvec' not in params:
            dual = np.zeros(self._deg)
        else:
            dual = params['yvec']
            check_vector(dual, name="dual", dim=self._deg, types=INTS+FLOATS)
            
        return _(xvec) + (dual + proj) @ proj
        
    def gradient(self, xvec, params={}):
        check_vector(xvec, name='xvec', dim = self._deg, types=INTS+FLOATS)
        if 'yvec' not in params:
            dual = np.zeros(self._deg)
        else:
            dual = params['yvec']
            check_vector(dual, name="dual", dim=self._deg, types=INTS+FLOATS)

        return self._func.gradient(xvec) + self._mat.T @ (dual + self._lambda * (self._mat @ xvec))

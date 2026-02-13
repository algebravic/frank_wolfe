"""
Function Classes
"""

import numpy as np
from scipy.optimize import minimize
from .np_util import check_array, check_vector, INTS, FLOATS


class Function:
    """
    A class for functions.
    """

    def __init__(self, deg, verbose=0):

        self._deg = deg
        self._verbose = verbose

    @property
    def degree(self):
        """ The degree of a function """
        return self._deg

    def __call__(self, xvec, params = None):
        """ apply the function """
        raise NotImplementedError

    def gradient(self, xvec, params = None):
        """ The gradient of a function """
        raise NotImplementedError

    def line_search(self, xvec, dvec, upper_bound = 1, params = None):
        """
        Find arg min_{t in [0,upper_bound]} f(x + td)
        Use L-BFGS-B by default.

        from scipy documentation:
        scipy.optimize.minimize(fun, x0, args=(), method=None, jac=None,
            hess=None, hessp=None, bounds=None,
            constraints=(), tol=None, callback=None, options=None)

        If g(t) = f(x + td), then g'(t) = d . grad f (x + td)
        """
        out_params = {} if params is None else params
        check_vector(xvec, name="xvec", dim=self.degree, types=INTS+FLOATS)
        check_vector(dvec, name="dvec", dim=self.degree, types=INTS+FLOATS)

        def gfun(_):
            return self(xvec + _[0] * dvec, params=out_params)

        def gderiv(_):
            return np.array([dvec @ self.gradient(xvec +
                                                  _[0] * dvec, params = out_params)])

        # options = {'iprint':99 if self._verbose > 0 else 0}
        # res = smin(gfun, np.zeros(1), method='TNC',
        #            jac=gderiv, bounds = [(0., upper_bound)])

        res = minimize(gfun, np.zeros(1), method='SLSQP', jac=gderiv,
                       bounds=[(0., upper_bound)])
        return res.x[0]

        # res = smin(gfun, np.zeros(1), method='L-BFGS-B', jac=gderiv,
        #            bounds = [(0., ub)], options=options)
        # gfun = lambda _: self(xvec + _ * dvec, params=params)
        # gderiv = lambda _: dvec @ self.gradient(xvec + _ * dvec,
        #          params=params)
        # options = {'disp': 3 if self._verbose > 0 else 0}
        # if ub <= 1.0e-4:
        #     return 0.0
        # res = minimize_scalar(gfun, method='bounded', bounds = (0., ub))
        # return res.x


class SeparableFunction(Function):
    """
    Given a list of objects of type Function, f[1], ..., f[m]
    create a separable function sum_i f[i](x[i]),
    where x[i] is a vector of length deg(f[i])
    """

    def __init__(self, lst):

        if not (isinstance(lst, list) and
                all(isinstance(_, Function) for _ in lst)):
            raise ValueError("Input must be list of functions")

        super().__init__(sum(_.degree for _ in lst))
        self._funs = lst.copy()
        self._inds = [0] + np.cumsum([_.degree for _ in lst]).tolist()

    def __call__(self, xvec, params = None):
        """
        Evaluate the function
        """
        out_params = {} if params is None else params
        check_vector(xvec, name='xvec', dim=self._deg, types=INTS+FLOATS)
        return sum((_(xvec[self._inds[ind]: self._inds[ind+1]], params=out_params)
                    for ind, _ in enumerate(self._funs)))

    def gradient(self, xvec, params = None):

        out_params = {} if params is None else params
        check_vector(xvec, name='xvec', dim=self._deg, types=INTS+FLOATS)
        return np.concatenate([_.gradient(
            xvec[self._inds[ind]: self._inds[ind + 1]], params = out_params)
                               for ind, _ in enumerate(self._funs)])


class AugmentedLagrangian(Function):
    """ Functions with augmented lagrangians """

    def __init__(self, func, mat, lambd, verbose=0):

        if not isinstance(lambd, FLOATS):
            raise ValueError("multplier must be a float")
        self._lambda = lambd

        if not isinstance(func, Function):
            raise ValueError("func must be of class Function")

        _, ndim = check_array(mat, name="mat", dims=2, types=INTS+FLOATS)

        if ndim != func.degree:
            raise ValueError("Degree of function incompatible with matrix")

        super().__init__(ndim, verbose=verbose)
        self._mat = mat.copy()
        self._func = func
        self._codeg = mat.shape[0]

    def _check_args(self, xvec, params = None):
        check_vector(xvec, name='xvec', dim=self._deg, types=INTS+FLOATS)
        proj = self._mat @ xvec
        out_params = {} if params is None else params
        if 'yvec' not in out_params:
            print("yvec is missing!")
            dual = np.zeros(self._deg)
        else:
            dual = out_params['yvec']
            check_vector(dual, name="dual", dim=self._codeg, types=INTS+FLOATS)
        return dual, proj

    def __call__(self, xvec, params = None):

        out_params = {} if params is None else params
        dual, proj = self._check_args(xvec, params = out_params)

        val = self._func(xvec) + (dual + 0.5 * self._lambda * proj) @ proj
        if self._verbose > 1:
            print(f"function={val}")

        return val

    def gradient(self, xvec, params = None):

        dual, proj = self._check_args(xvec, params=params)

        val = (self._func.gradient(xvec)
               + self._mat.T @ (dual + self._lambda * proj))

        if self._verbose > 1:

            print(f"gradient={val}")

        return val

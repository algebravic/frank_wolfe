"""
Frank Wolfe Classes

From the paper 'Frank-Wolfe Splitting via Augmented Lagrangian Method' by Gidel, Pedregosa and Lacoste-Julien

Setup: We have a big vector x = (x^(1), ..., x^(m)) in X = X_1 x ... x X_m subset R^n,
and a matrix M such that we require M x = 0.

And we have a real valued function f: X --> R, so that we can calculate
the gradient of L(x) := f(x) + <y, Mx > + lambda/2 || M x ||^2, for a fixed y.
We're interested in finding arg min_{x in X, Mx=0} f(x).

If we're interested in minimizing a function over the intersection of
a bunch of sets, we make each of X_i a 'replica', and M a block
matrix, for example the first bunch of columns a bunch of stacked
negative identity matrices, and the remainder to the right the tensor
product of an identity matrix with an identity matrix

We can either just put the function on the 0-th block, and zeros elsewhere,
or we can put multiples of f on each block (what should they be?).

The gradient of L(x) is grad f(x) + M^T y + lambda (M^T M) x

"""

from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from func import Function
from oracles import LinearMinimizationOracle

class FrankWolfe:

    def __init__(self, func, lmo):
        if not isinstance(lmo, LinearMinimizationOracle):
            raise ValueError("lmo must be of type LinearMinimizationOracle")

        if not isinstance(func, Function):
            raise ValueError("func must be of type Function")

        if lmo.degree != func.degree:
            raise ValueError("Degrees of func and lmo don't match")

        self._func = func
        self._lmo = lmo
        self._deg = func.degree
        self._xvec = lmo(np.random.randn(self.degree))
        
    @property
    def xvec(self):
        return self._xvec

    def __call__(self, params={}):
        raise NotImplementedError

class PlainFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo):
        super().__init__(func, lmo)

    def __call__(self, params={}):

        svec = self._lmo(self._func.gradient(self._xvec, params=params))
        gamma = self._func.line_search(self._xvec, svec, ub=1.0, params=params)
        self._xvec =  (1-gamma) * self._xvec + gamma * svec

class AwayStepFrankWolfe:

    def __init__(self, func, lmo):

        super().__init__(func, lmo)
        self._svecs = self._xvec.copy().reshape((-1, 1))
        self._alphas = np.ones(1)

    def __call__(self, params={}):

        drop_step = True

        while drop_step:

            grad = self._func.gradient(self._xvec, **params)
            svec = self._lmo(grad)
            dots = grad @ self._svecs
            where = np.argmax(dots)
            vvec = self._svecs[:, where]
            gap_away = grad @ (vvec - svec)

            gap_fw = grad @ (xvec - svec)
            # update svecs to include xvec and svec
            self._svecs = np.concatenate([self._svecs, svec.reshape((-1, 0))])
            d_coeffs = np.zeros(self._svecs.shape[1])
            
            # dcoeff is the coefficients of 
            if gap_fw > gap_away:
                x_coeff = -1
                dvec = svec - xvec
                d_coeffs[-1] = 1
                gamma_max = 1
            else:
                dvec = xvec - vvec
                x_coeff = 1
                d_coeffs[where] = -1
                # find the definition of alphas
                gamma_max = alphas[where]/(1-alphas[where])

            gamma = self._func.line_search(self._xvec, dvec, ub=gamma_max, params=params)
            if gamma < gamma_max:
                drop_step = False

            self._xvec += gamma * dvec
            # we always should have self._svecs @ self._alphas = xvec
            new_alphas = np.concatenate([self._alphas, 0])
            d_coeffs += gamma * x_coeff * new_alphas
            new_alphas += gamma * d_coeffs
            # Find the active set
            active = new_alphas > 0
            self._alphas = new_alphas[active]
            self._svecs = self._svecs[:, active]

def standard_step(iteration):

    return 2.0 / (iteration + 1)

def augmented_lagrangian_method(func, lmo, mmat, lambd=1.0, method=AwayStepFrankWolfe, n_iter=100, stepper=standard_step, trace=None):

    if not isinstance(func, Function):
        raise ValueError("func must be of class Function")

    if not isinstance(lmo, LinearMinimizationOracle):
        raise ValueError("lmo must be of class LinearMinimizationOracle")

    if not isssubclass(method, FrankWolfe):
        raise ValueError("method must be a subclass of FrankWolfe")

    # check degrees

    mdim, ndim = check_array(mmat, name="mmat", dims=2, types=INTS+FLOATS)

    if not (lmo.degree == func.degree and lmo.degree == ndim):
        raise ValueError("Incompatible degrees")

    prox_fn = ProximalFunction(func, mmat, lambd)
    fw_iter = method(prox_fn, lmo)

    yvec = np.zeros(ndim)

    for iteration in range(n_iter):

        fw_iter(params={yvec: yvec})
        xnew = fw_iter.xvec
        ynew = yvec + stepper(iteration) * mmat @ xnew
        delta_x = xnew - xvec
        xvec = xnew
        delta_y = ynew - yvec
        yvec = ynew

        if trace is not None and (iteration + 1) % trace == 0:n
            print("At iteration {}, primal gap={}, dual gap={}".format(
                iteration + 1, np.linalg.norm(mmat @ xvec), np.linalg_norm(delta_x)))
            
    

"""
Frank Wolfe Classes

From the paper 'Frank-Wolfe Splitting via Augmented Lagrangian Method' by Gidel, Pedregosa and Lacoste-Julien

"""

from np_util import check_array, check_vector, INTS, FLOATS
import numpy as np
from func import Function
from oracles import LinearMinimizationOracle
from func import ProximalFunction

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

class FrankWolfe:

    def __init__(self, func, lmo, verbose=0, small_epsilon=1.0e-8, init=None, nsamples=1):
        if not isinstance(lmo, LinearMinimizationOracle):
            raise ValueError("lmo must be of type LinearMinimizationOracle")

        if not isinstance(func, Function):
            raise ValueError("func must be of type Function")

        if lmo.degree != func.degree:
            raise ValueError("Degrees of func and lmo don't match")

        self._func = func
        self._lmo = lmo
        self._deg = func.degree
        if init is not None:
            check_vector(init, name="init", dim=self._deg, types=INTS+FLOATS)
            self._xvec = init # We trust that this is feasible
        else:
            self._xvec = random_point_in_simplex(lmo, nsamples=nsamples, verbose=verbose)
        self._small_epsilon = small_epsilon
        
    @property
    def xvec(self):
        return self._xvec.copy() # Otherwise changes will propagate

    @property
    def degree(self):
        return self._deg

    def __call__(self, params={}):
        raise NotImplementedError

    @property
    def stats(self):
        return None

class PlainFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, verbose=0, init=None, **args):
        super().__init__(func, lmo, verbose=verbose, init=init)

    def __call__(self, params={}, verbose=0):

        svec = self._lmo(self._func.gradient(self._xvec, params=params), verbose=verbose).astype(float)
        gamma = self._func.line_search(self._xvec, svec - self._xvec, ub=1.0, params=params)
        self._xvec =  (1-gamma) * self._xvec + gamma * svec

class AwayStepFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, verbose=0, init=None, **args):

        super().__init__(func, lmo, verbose=verbose, init=init)
        self._svecs = self._xvec.copy().reshape((-1, 1))
        self._alphas = np.ones(1)

    def __call__(self, params={}, verbose=0):

        drop_step = True

        n_steps = 0

        while drop_step:

            n_steps += 1
            if verbose > 1:
                print("At step {}, xvec={}".format(n_steps, self._xvec))

            grad = self._func.gradient(self._xvec, params=params)
            if verbose > 1:
                print("gradient={}".format(grad))
            svec = self._lmo(grad, verbose=verbose).astype(float) # we want arg max
            dots = grad @ self._svecs
            where = np.argmax(dots)
            vvec = self._svecs[:, where]
            # update svecs to include svec
            new_svecs = np.concatenate([self._svecs, svec.reshape((-1, 1))], axis=1)
            new_alphas = np.concatenate([self._alphas, [0]])
            # dcoeffs is the coefficients of d
            # That is: dvecs = new_svecs @ d_coeffs + x_coeff * xvec
            d_coeffs = np.zeros(new_alphas.shape[0])

            # we always should have self._svecs @ self._alphas = xvec
            
            gap_fw = grad @ (self._xvec - svec)
            gap_away = grad @ (vvec - self._xvec)

            if verbose > 0:
                print("gap_fw={}, gap_away={}".format(gap_fw,gap_away))
            
            if gap_fw >= gap_away:
                x_coeff = -1
                dvec = svec - self._xvec
                d_coeffs[-1] = 1
                gamma_max = 1
            else:
                dvec = self._xvec - vvec
                x_coeff = 1
                d_coeffs[where] = -1
                # find the definition of alphas
                alpha_w = self._alphas[where]
                # gamma_max = alpha_w/(1-alpha_w) if alpha_w < 0.5 else 1.0
                gamma_max = alpha_w/(1-alpha_w)

            gamma = self._func.line_search(self._xvec, dvec, ub=gamma_max, params=params)
            if verbose > 0:
                print("||dvec|| = {}".format(np.linalg.norm(dvec)))
                fun_arg = self._xvec + gamma * dvec
                print("derivative of function at opt = {}".format(dvec @ self._func.gradient(fun_arg, params=params)))
                print("optimal value of function at opt = {}".format(self._func(fun_arg, params=params)))
                print("gamma={}, gamma_max={}".format(gamma, gamma_max))
            if gamma < gamma_max:
                drop_step = False

            d_coeffs += x_coeff * new_alphas
            if verbose > 0:
                # check dvec == new_svecs @ d_coeffs
                print("dvec check={}".format(np.linalg.norm(dvec - (new_svecs @ d_coeffs))))
                
            # self._xvec += gamma * dvec

            new_alphas += gamma * d_coeffs
            # Find the active set
            if verbose > 0:
                print("new_alphas={}".format(new_alphas))
            active = new_alphas > 0
            # Note, sum(new_alphas) = 1 (i.e. a convex combination)
            # and self._svec @ alphas == xvec
            # We need to eliminate alphas that are close to 0,
            # but the criterion should be that ||alpha * svec|| <= epsilon * ||xvec||
            # active = new_alphas > self._small_epsilon
            scaled_vecs = new_svecs * new_alphas.reshape((1, -1))
            scaled_norms = np.linalg.norm(scaled_vecs, axis=0)
            active = scaled_norms > self._small_epsilon * scaled_norms.sum()
            self._alphas = new_alphas[active]
            self._alphas /= self._alphas.sum()
            if verbose > 0:
                print("trimmed alphas={}".format(self._alphas))
            self._svecs = new_svecs[:, active]
            self._xvec = self._svecs @ self._alphas
            if verbose > 0:
                print("# active={}".format(active.sum()))

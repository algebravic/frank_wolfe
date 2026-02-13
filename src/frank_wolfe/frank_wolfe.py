"""
Frank Wolfe Classes

From the paper 'Frank-Wolfe Splitting via Augmented Lagrangian Method'
 by Gidel, Pedregosa and Lacoste-Julien

"""
import numpy as np
from .np_util import check_vector, INTS, FLOATS
from .func import Function
from .oracles import LinearMinimizationOracle
from .simplex import random_point_in_simplex


class SimpleStats:

    def __init__(self):

        self._counts = 0
        self._total = 0
        self._total_sq = 0
        self._value = None
        self._total_delta = 0
        self._total_delta_sq = 0

    def __call__(self, val):

        self._counts += 1
        self._total += val
        self._total_sq += val ** 2

        if self._value is not None:
            diff = val - self._value
            self._total_delta += diff
            self._total_delta_sq += diff ** 2
        self._value = val

    @property
    def mean(self):

        return self._total / self._counts

    @property
    def mean_delta(self):

        return self._total_delta / (self._counts - 1)

    @property
    def std(self):

        return np.sqrt((self._total_sq / self._counts) - self.mean ** 2)

    @property
    def std_delta(self):

        return np.sqrt((self._total_delta_sq / (self._counts - 1))
                       - self.mean_delta ** 2)


class FrankWolfe:

    def __init__(self, func, lmo,
                 verbose=0, small_epsilon=1.0e-8, init=None, nsamples=1,
                 **args):
        if not isinstance(lmo, LinearMinimizationOracle):
            raise ValueError("lmo must be of type LinearMinimizationOracle")

        if not isinstance(func, Function):
            raise ValueError("func must be of type Function")

        if lmo.degree != func.degree:
            raise ValueError("Degrees of func ({})and lmo ({}) don't match".format(func.degree, lmo.degree))

        self._func = func
        self._lmo = lmo
        self._deg = func.degree
        if init is not None:
            check_vector(init, name="init", dim=self._deg, types=INTS+FLOATS)
            self._xvec = init.copy()  # We trust that this is feasible
        else:
            self._xvec = random_point_in_simplex(lmo,
                                                 nsamples=nsamples,
                                                 verbose=verbose)
        self._verbose = verbose
        self._small_epsilon = small_epsilon

    @property
    def xvec(self):
        return self._xvec.copy()  # Otherwise changes will propagate

    @property
    def degree(self):
        return self._deg

    def __call__(self, params={}):
        raise NotImplementedError

    @property
    def stats(self):
        return None


class PlainFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, **args):
        self._gammas = SimpleStats()
        super().__init__(func, lmo, **args)

    def __call__(self, params={}, verbose=0):

        svec = self._lmo(self._func.gradient(self._xvec, params=params),
                         verbose=verbose).astype(float)
        step = svec - self._xvec
        gamma = self._func.line_search(self._xvec, step, ub=1.0, params=params)
        self._gammas(gamma)
        self._xvec += gamma * step

    @property
    def stats(self):

        return ('gamma', self._gammas.mean, self._gammas.std)


class AwayStepFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, **args):

        super().__init__(func, lmo, **args)
        # svecs: an m by n array of the used atoms
        # alphas: the convex combination of the elements
        # of svecs that yield xvec
        self._svecs = self._xvec.copy().reshape((-1, 1))
        self._alphas = np.ones(1)
        self._gammas = SimpleStats()
        self._alpha_size = SimpleStats()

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
            # we want arg max
            svec = self._lmo(grad, verbose=verbose).astype(float)
            dots = grad @ self._svecs
            where = np.argmax(dots)
            vvec = self._svecs[:, where]
            # update svecs to include svec
            new_svecs = np.concatenate([self._svecs,
                                        svec.reshape((-1, 1))], axis=1)
            new_alphas = np.concatenate([self._alphas, [0]])
            # dcoeffs is the coefficients of d
            # That is: dvecs = new_svecs @ d_coeffs + x_coeff * xvec
            d_coeffs = np.zeros(new_alphas.shape[0])

            # we always should have self._svecs @ self._alphas = xvec

            gap_fw = grad @ (self._xvec - svec)
            gap_away = grad @ (vvec - self._xvec)

            if verbose > 0:
                print("gap_fw={}, gap_away={}".format(gap_fw, gap_away))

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

            gamma = self._func.line_search(self._xvec, dvec, ub=gamma_max,
                                           params=params)
            if verbose > 0:
                print("||dvec|| = {}".format(np.linalg.norm(dvec)))
                fun_arg = self._xvec + gamma * dvec
                print("derivative of function at opt = {}".format(
                    dvec @ self._func.gradient(fun_arg, params=params)))
                print("optimal value of function at opt = {}".format(
                    self._func(fun_arg, params=params)))
                print("gamma={}, gamma_max={}".format(gamma, gamma_max))
            if gamma < gamma_max:
                drop_step = False

            d_coeffs += x_coeff * new_alphas
            if verbose > 0:
                # check dvec == new_svecs @ d_coeffs
                print("dvec check={}".format(
                    np.linalg.norm(dvec - (new_svecs @ d_coeffs))))

            # self._xvec += gamma * dvec

            self._gammas(gamma)
            new_alphas += gamma * d_coeffs
            # Find the active set
            if verbose > 0:
                print("new_alphas={}".format(new_alphas))
            active = new_alphas > 0
            # Note, sum(new_alphas) = 1 (i.e. a convex combination)
            # and self._svec @ alphas == xvec
            # We need to eliminate alphas that are close to 0,
            # but the criterion should be that
            #      ||alpha * svec|| <= epsilon * ||xvec||
            # active = new_alphas > self._small_epsilon
            scaled_vecs = new_svecs * new_alphas.reshape((1, -1))
            scaled_norms = np.linalg.norm(scaled_vecs, axis=0)
            active = scaled_norms > self._small_epsilon * scaled_norms.sum()
            self._alphas = new_alphas[active]
            self._alpha_size(len(self._alphas))
            self._alphas /= self._alphas.sum()
            if verbose > 0:
                print("trimmed alphas={}".format(self._alphas))
            self._svecs = new_svecs[:, active]
            self._xvec = self._svecs @ self._alphas
            if verbose > 0:
                print("# active={}".format(active.sum()))

    @property
    def stats(self):

        return (('gamma', self._gammas.mean, self._gammas.std),
                ('alpha size', self._alpha_size.mean, self._alpha_size.std),
                ('delta alpha size', self._alpha_size.mean_delta,
                 self.alpha_size.std_delta))

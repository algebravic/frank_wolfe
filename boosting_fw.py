"""
The method from 'Boosting Frank-Wolfe by Chasing Gradients'
arXiv:2003.06369, March 13 2020
by Cyrille Combettes and Sebastian Pokutta

The basic idea is the following (see section 3.2 and the preceding paragraph on page 5)

In gradient descent we'd like to update a point x to the point $x - \eta \nabla f(x)$
However, this point might not be feasible (we're assuming that the feasible set, C,
is convex.  So we'd like to solve

$\arg \min_{d \in \text{cone}(V-x)} \frac 1 2 || - \nabla f(x) - d ||^2
and use d in the place of $-\nabla f(x)$.  Here V is the set of atoms,
and C = conv(V).  In order to maintain feasibility, we have to scale d.
If d = sum_{v \in V} \lambda_v (v-x), where \lambda_v > 0,
we scale this by dividing by 1/\sum_v \lambda_v, so that d+x will become
a convex combination of elements of V.

In order to do this we run the nonnegative matching pursuit algorithm in
'Greedy Algorithms for Cone Constrained Optimization with Convergence Guarantees'
by Francesco Locatello, Michael Tschannen, Gunnar Rätsch and Martin Jaggi
in 31st Conference on Neural Information Processing Systems (NIPS 2017), Long Beach, CA, USA

For practicality, one only runs their algorithm for a small number of steps, instead of
to numerical convergence.

This has the advantage that one doesn't need to explicitly store previous 'good' vertices
as in the Away Frank Wolfe method.
"""

from frank_wolfe import FrankWolfe
import numpy as np
from np_util import check_array, check_vector, INTS, FLOATS

def align(dvec, dvecp):

    dim = check_array(dvec, name='dvec', dims=1, types=INTS+FLOATS)[0]
    check_vector(dvecp, name='dvecp', dim=dim, types=INTS+FLOATS)
    dpnorm = np.linalg.norm(dvecp)
    if dpnorm == 0.0:
        return -1
    return (dvec @ dvecp)/(np.linalg.norm(dvec) * dpnorm)

class BoostedFrankWolfe(FrankWolfe):

    def __init__(self, func, lmo, verbose=0, init=None, rounds=5, delta=1.0e-3):
        super().__init__(func, lmo, verbose=verbose, init=init)

        self._rounds = rounds
        self._delta = delta
        self._round_counter = 0
        self._round_square = 0
        self._calls = 0

    def __call__(self, params={}, verbose=0):

        # Algorithm 2 on page 6 of the Combettes-Pokutta paper
        # This is inner loop starting for k=0 to K-1

        self._calls += 1

        dvec = np.zeros(self._deg)
        big_lambda = 0.0
        counter = 0

        for kint in range(self._rounds):

            counter += 1

            grad = self._func.gradient(self._xvec, params=params)
            rvec = - grad - dvec
            vvec = self._lmo(-rvec) # arg max < r, v>

            rval = rvec @ (vvec - self._xvec)
            dval = rvec @ (-dvec)
            ddenom = np.linalg.norm(dvec)

            choose = ddenom > self._small_epsilon and dval > rval * ddenom
            uvec = - dvec / ddenom if choose else vvec - self._xvec

            lam = (rvec @ uvec) / (uvec @ uvec)
            dnew = dvec + lam * uvec
            if align(-grad, dnew) - align(-grad, dvec) >= self._delta:
                dvec = dnew
                big_lambda = (big_lambda * (1 - lam / ddenom)) if choose else (big_lambda + lam)
            else:
                break

        self._round_counter += counter
        self._round_square += counter * counter

        step = dvec / big_lambda
        # should we do a line search here?
        # Yes.  In the paper, he does 3 things, including line search
        gamma = self._func.line_search(self._xvec, step, ub=1.0, params=params)
        self._xvec += gamma * step

    @property
    def stats(self):
        return (self._round_counter, self._calls)

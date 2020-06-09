"""
Augmented Frank-Wolfe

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
from func import ProximalFunction
from frank_wolfe import FrankWolfe, PlainFrankWolfe, AwayStepFrankWolfe
from boosting_fw import BoostedFrankWolfe

METHODS = dict(plain=PlainFrankWolfe,
               away=AwayStepFrankWolfe,
               boosted=BoostedFrankWolfe)

def standard_step(iteration):

    return 2.0 / (iteration + 1)

def augmented_lagrangian_method(func, lmo, mmat,
                                lambd=1.0,
                                method_name='away',
                                n_iters=100,
                                stepper=standard_step,
                                trace=None,
                                verbose=0,
                                init=None,
                                nsamples=1,
                                rounds=1):

    if not isinstance(func, Function):
        raise ValueError("func must be of class Function")

    if not isinstance(lmo, LinearMinimizationOracle):
        raise ValueError("lmo must be of class LinearMinimizationOracle")

    method = METHODS.get(method_name, PlainFrankWolfe)

    if not issubclass(method, FrankWolfe):
        raise ValueError("method must be a subclass of FrankWolfe")

    # check degrees

    mdim, ndim = check_array(mmat, name="mmat", dims=2, types=INTS+FLOATS)

    if not (lmo.degree == func.degree and lmo.degree == ndim):
        raise ValueError("Incompatible degrees")

    prox_fn = ProximalFunction(func, mmat, lambd, verbose=verbose)
    fw_iter = method(prox_fn, lmo, verbose=verbose, init=init, rounds=rounds, nsamples=nsamples)

    xvec = fw_iter.xvec

    yvec = np.zeros(prox_fn._mat.shape[0])

    for iteration in range(n_iters):

        fw_iter(params=dict(yvec=yvec), verbose=verbose)
        xnew = fw_iter.xvec
        ynew = yvec + stepper(iteration) * mmat @ xnew
        delta_x = xnew - xvec
        xvec = xnew
        delta_y = ynew - yvec
        yvec = ynew

        if trace is not None and (iteration + 1) % trace == 0:
            print("At iteration {}, ||yvec|| = {}, primal gap={}, dual gap={}".format(
                iteration + 1, np.linalg.norm(yvec), np.linalg.norm(mmat @ xvec), np.linalg.norm(delta_y)))
    print("stats={}".format(fw_iter.stats))
    return fw_iter.xvec

"""
Some tests for frank_wolfe
"""

import numpy as np
from np_util import check_vector, check_array, INTS, FLOATS
from scip_oracles import ScipLinearProgrammingOracle as SLPO
from entropy_fw import minimize_entropy
from plain_fw import plain
from entropy import BinaryEntropyFunction
from augmented_fw import METHODS

def get_problem(ndim, scale=0.3):
    small = int(round(scale * ndim))
    amat = np.random.randint(0, 2, (small, ndim))
    xvec = np.random.randint(0, 2, ndim)
    bvec = amat @ xvec

    return amat, bvec, xvec

def log_likelihood(probs, xvec):
    """
    probs is a vector of probabilities, xvec a 0/1 vector
    """
    ndim = check_array(probs, name='probs', dims=1, types=FLOATS)[0]
    if (abs(probs - 0.5) > 0.5).any():
        raise ValueError("probs must be a probability vector")
    check_vector(xvec, name='xvec', dim=ndim, types=INTS)
    if not ((xvec == 0) | (xvec == 1)).all():
        raise ValueError("xvec must be a 0/1 vector")

    # sum_i x[i] * log(p[i]/(1-p[i])) + sum_i log(1-p[i])

    num = np.log(probs)
    denom = np.log(1-probs)
    return ((num - denom)[xvec.astype(bool)].sum() + denom.sum()) / np.log(2.0)

def binary_test(problem, chunk=8, trace=1, n_iters=100, lambd=1.0, verbose=0, nsamples=1, method_name='away', rounds=1):

    # Find Coeffs

    amat, bvec, soln = problem

    small, ndim = amat.shape

    lmo = []
    cmat = np.empty((0, ndim))
    dvec = np.empty(0)
    for ind, indx in enumerate(range(0, small, chunk)):

        lmo.append(SLPO(cmat, dvec, cmat=amat[indx : indx + chunk], dvec=bvec[indx: indx + chunk], name='lmo%d' % ind,
                        varname='x_%d' % ind, boolean=True))

    xvec = minimize_entropy(lmo,
                            lambd=lambd,
                            n_iters=n_iters,
                            trace=trace,
                            verbose=verbose,
                            nsamples=nsamples,
                            method_name=method_name,
                            rounds=rounds)

    print("log likelihood={}".format(log_likelihood(xvec[: ndim], soln)))
    return xvec[: ndim]

def linear_test(problem, trace=None, n_iters=100, method_name='away', delta=1.0e-10, rounds=5, verbose=0):

    # Find Coeffs

    amat, bvec, soln = problem

    small, ndim = amat.shape

    # make the bounds matrix

    method = METHODS.get(method_name, None)
    if method is None:
        raise ValueError("{} is an unknown Frank-Wolfe method".format(method_name))

    cmat = np.concatenate([np.identity(ndim), - np.identity(ndim)], axis=0)
    dvec = np.concatenate([np.ones(ndim), np.zeros(ndim)])

    lmo = SLPO(cmat, dvec, cmat=amat, dvec=bvec, name='lmo', varname='x', boolean=False)

    func = BinaryEntropyFunction(ndim)

    xvec, fval = plain(func, lmo, n_iters=n_iters, delta=delta, method=method, trace=trace, rounds=rounds, verbose=verbose)
    print("log likelihood={}".format(log_likelihood(xvec, soln)))
    return xvec, fval

def get_pattern(ndim):

    pattern = np.zeros((ndim, ndim + 1))
    pattern[:, 0] = -1
    pattern[:, 1:] = np.identity(ndim)

    return pattern

    
    
    
    

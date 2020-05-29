"""
Minimize binary entropy over an intersection of constraints
"""

from frank_wolfe import FrankWolfe, PlainFrankWolfe, AwayStepFrankWolfe, augmented_lagrangian_method
from func import Function
from oracles import LinearMinimizationOracle, SeparableOracle
from np_util import check_array, check_vector, INTS, FLOATS

def binary_entropy(xval):

    if not isinstance(xval, FLOATS):
        raise ValueError("xval must be a float")

    if not (xval >= 0 and xval <= 1):
        raise ValueError("xval not in [0,1]")

    if xval == 0.0 or xval == 1.0:
        return 0.0
    return xval * np.log(xval) + (1-xval) * np.log(1-xval)
    

class BinaryEntropyFunction(Function):

    def __init__(self, deg):

        if not (isinstance(deg, INTS) and deg > 0):
            raise ValueError("deg must be a positive integer")

        super().__init__(deg)

    def __call__(self, xvec):

        check_vector(xvec, name="xvec", dim=self._deg, types=INTS+FLOATS)
        if not (xvec >= 0 and xvec <=1).all():
            raise ValueError("xvec must be in [0,1]^n")
        bad = xvec == 0 or xvec == 1
        good = xvec[~bad]
        return - (good * np.log(good) + (1-good) * np.log(good))

    def gradient(self, xvec):

        check_vector(xvec, name="xvec", dim=self._deg, types=INTS+FLOATS)
        if not (xvec >= 0 and xvec <=1).all():
            raise ValueError("xvec must be in [0,1]^n")
        bad = xvec == 0 or xvec == 1
        val = np.zeros(self._deg)
        val[xvec==1] = -np.inf
        val[xvec==0] = np.inf

        # D (x log(x)) = log(x) + 1
        # D (-x log (x) - (1-x) log(1-x)) = - log(x) - 1 + log(1-x) + 1 = log(1/x - 1)

        val[~bad] = np.log(1 / xvec[~bad] - 1)

        return val

def minimize_entropy(lst, lambd=1.0, n_iters=100, trace=None, method=AwayStepFrankWolfe):
    """
    Given a list of minimization oracles, and a connection matrix, minimize binary entropy.
    """
    if not (isinstance(lst, list) and len(lst) > 0 and all(isinstance(_, LinearMinimizationOracle) for _ in lst)):
        raise ValueError("lmo must be a nonempty list of LinearMinimizationOracle")

    if len(set([_.degree for _ in lst])) != 1:
        raise ValueError("All degrees must be the same")

    small_degree = lst[0].degree
    
    lmo = SeparableOracle(lst)
    
    deg = lmo.degree

    entropy = BinaryEntropyFunction(deg) # allow all coordinates to participate

    xvec = lmo(np.random.randn(deg)) # maybe there's something better?

    # make up the matrix

    mmat = np.zeros(((len(lst) - 1) * small_degree, deg))

    for ind in range(len(lst) - 1):
        mmat[ind * small_degree : (ind+1) * small_degree, 0 : small_degree] = - np.identity(small_degree)
        mmat[ind * small_degree : (ind+1) * small_degree, (ind+1) * small_degree, (ind+2) * small_degree] = np.identity(small_degree)

    return = augmented_lagrangian_method(entropy, lmo, mmat, lambd=lambd, n_iter=n_iter, trace=trace, method=method)


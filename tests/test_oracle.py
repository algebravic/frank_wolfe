from cvxpy_oracles import CvxLinearProgrammingOracle
import numpy as np

def test(mdim, ndim, solver=None):

    amat = np.empty((0, ndim))
    bvec = np.empty(0)
    xvec = np.random.randint(0, 2, ndim)
    cmat = 2 * np.random.randint(0, 2, (mdim, ndim)) - 1
    dvec = cmat @ xvec

    return CvxLinearProgrammingOracle(amat, bvec, cmat=cmat, dvec=dvec, boolean=True, solver=solver)


    

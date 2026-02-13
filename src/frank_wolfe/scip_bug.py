import numpy as np
from pyscipopt import Model, quicksum

def bug(mdim, ndim, ntimes=1, vtype='B', verbose=0):

    model = Model()
    amat = 2 * np.random.randint(0, 2, (mdim, ndim)) - 1
    xvec = np.random.randint(0, 2, ndim) if vtype == 'B' else np.random.randn(ndim)
    bvec = amat @ xvec
    vars = [model.addVar(vtype=vtype, name="x_%d" % _) for _ in range(ndim)]

    for ind in range(mdim):
        model.addCons(quicksum(amat[ind, _] * vars[_] for _ in range(ndim)) == bvec[ind])
    
    model.enableReoptimization()

    for ind in range(ntimes):

        obj_vec = np.random.randn(ndim)
        model.freeReoptSolve()
        model.hideOutput(verbose <= 1)
        model.chgReoptObjective(quicksum(obj_vec[_] * vars[_] for _ in range(ndim)), "minimize")
        model.optimize()

        status = model.getStatus()

        if status == "infeasible":
            raise ValueError("The problem is infeasible")

        soln = np.array([model.getVal(vars[_]) for _ in range(ndim)])

        if verbose > 0:
            print("Objective Value = {}".format(obj_vec @ soln))
        
        if vtype == 'B':
            yield soln.round().astype(np.int8)
        else:
            yield soln
        

"""
"""

import numpy as np
from np_util import INTS, FLOATS, check_vector, check_array
from oracles import LinearProgrammingOracle
from pyscipopt import Model, quicksum

class ScipLinearProgrammingOracle(LinearProgrammingOracle):

    def __init__(self, amat, bvec, cmat=None, dvec=None, name=None, varname=None, boolean=False):

        super().__init__(amat, bvec, cmat=cmat, dvec=dvec, name=name, varname=varname, boolean=boolean)
        # create the model
        self._model = Model("oracle" if name is None else name)
        mdim, ndim = amat.shape

        # does pyscipopt have a way of specifying Ax <= b, or do I have to do it one row at a time?
        
        vtype = 'B' if boolean else 'C'
        self._vars = [self._model.addVar(vtype=vtype, name="%s_%d" % (self._stem, _))
                      for _ in range(ndim)]
        self._indices = [_.getIndex() for _ in self._vars]
        for ind in range(mdim):
            self._model.addCons(quicksum(amat[ind, _] * self._vars[_] for _ in range(ndim)) <= bvec[ind])

        if cmat is not None:
            mdim1, ndim1 = cmat.shape
            for ind in range(mdim1):
                self._model.addCons(quicksum(cmat[ind, _] * self._vars[_] for _ in range(ndim)) == dvec[ind])
        
    def __call__(self, cvec, verbose=0):
        check_vector(cvec, name="cvec", dim=self._dim, types=INTS+FLOATS)
        self._model.enableReoptimization() # necessary to allow changing the objective
        # self._model.freeReoptSolve() # necessary to allow changing the objective

        self._model.freeReoptSolve() # necessary before changing the objective
        self._model.chgReoptObjective(quicksum(cvec[_] * self._vars[_] for _ in range(self._dim)), "minimize")
        self._model.hideOutput(verbose < 1)

        self._model.optimize()

        status = self._model.getStatus()

        if status == "infeasible":
            raise ValueError("The problem is infeasible")

        soln = np.array([self._model.getVal(self._vars[_]) for _ in range(self._dim)])
        if verbose > 0:
            print("Got a solution")
        if self._boolean:
            return soln.round().astype(np.int8)
        else:
            return soln

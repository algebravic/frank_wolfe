"""
Use Scip integer Programming as a linear minimimization oracle.
"""

import numpy as np
from pyscipopt import Model, quicksum
from .np_util import INTS, FLOATS, check_vector
from .oracles import LinearProgrammingOracle


class ScipLinearProgrammingOracle(LinearProgrammingOracle):

    def __init__(self, amat, bvec, cmat=None, dvec=None,
                 name=None, varname=None, boolean=False):

        super().__init__(amat, bvec, cmat=cmat, dvec=dvec,
                         name=name, varname=varname, boolean=boolean)
        # create the model
        self._model = Model("oracle" if name is None else name)
        mdim, ndim = amat.shape

        # does pyscipopt have a way of specifying Ax <= b,
        # or do I have to do it one row at a time?

        vtype = 'B' if boolean else 'C'
        self._vars = [self._model.addVar(vtype=vtype, name="%s_%d"
                                         % (self._stem, _))
                      for _ in range(ndim)]

        self._obj_var = self._model.addVar(vtype='C', name='obj', lb=0)
        self._obj_cons = None
        for ind in range(mdim):
            self._model.addCons(quicksum(amat[ind, _] * self._vars[_]
                                         for _ in range(ndim)) <= bvec[ind])

        if cmat is not None:
            mdim1, ndim1 = cmat.shape

            for ind in range(mdim1):
                self._model.addCons(quicksum(
                    cmat[ind, _] * self._vars[_] for _ in range(ndim))
                                    == dvec[ind])

    def __call__(self, cvec, verbose=0):
        check_vector(cvec, name="cvec", dim=self._deg, types=INTS+FLOATS)
        self._model.enableReoptimization()
        # necessary to allow changing the objective
        # self._model.freeReoptSolve()

        self._model.freeReoptSolve()  # necessary before changing the objective
        if verbose > 2:
            print("New Objective = {}".format(cvec))
        self._model.chgReoptObjective(quicksum(cvec[_] * self._vars[_]
                                               for _ in range(self._deg)),
                                      "minimize")
        self._model.hideOutput(verbose < 3)

        self._model.optimize()

        status = self._model.getStatus()

        if status == "infeasible":
            raise ValueError("The problem is infeasible")

        soln = np.array([self._model.getVal(self._vars[_])
                         for _ in range(self._deg)])

        if self._boolean:
            return soln.round().astype(np.int8)
        else:
            return soln

    def project(self, yvec, verbose=0):
        """
        Calculate arg min_x ||x-y||^2.
        """
        check_vector(yvec, name="yvec", dim=self._deg, types=INTS+FLOATS)
        self._model.enableReoptimization()
        # necessary to allow changing the objective

        self._model.freeReoptSolve()  # necessary before changing the objective
        if verbose > 2:
            print("New projection point = {}".format(yvec))
        self._model.chgReoptObjective(self._obj_var, "minimize")
        quad_term = quicksum(_ ** 2 for _ in self._vars)
        lin_term = quicksum(yvec[ind] * _ for ind, _ in enumerate(self._vars))
        if self._obj_cons is not None:
            self._model.delCons(self._obj_cons)
        self._obj_cons = self._model.addCons(self._obj_var >=
                                             quad_term - 2 * lin_term +
                                             (yvec * yvec).sum())
        self._model.hideOutput(verbose < 3)

        self._model.optimize()

        status = self._model.getStatus()

        if status == "infeasible":
            raise ValueError("The problem is infeasible")

        soln = np.array([self._model.getVal(self._vars[_])
                         for _ in range(self._deg)])

        if self._boolean:
            return soln.round().astype(np.int8)
        else:
            return soln

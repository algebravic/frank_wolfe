from oracles import LinearProgrammingOracle
from np_util import check_array, check_vector, INTS, FLOATS
import cvxpy as cp

class CvxLinearProgrammingOracle(LinearProgrammingOracle):

    def __init__(self, amat, bvec, cmat=None, dvec=None, name=None, varname=None, boolean=False, solver=None):

        super().__init__(amat, bvec, cmat=cmat, dvec=dvec, name=name, varname=varname, boolean=boolean)
        # create the model
        self._name = name
        self._solver = solver
        mdim, ndim = amat.shape

        self._vars = cp.Variable(ndim, name=varname if varname is not None else "x", boolean=boolean)

        self._constraints = [amat @ self._vars <= bvec] if mdim > 0 else []

        for ind in range(mdim):
            self._model.addCons(quicksum(amat[ind, _] * self._vars[_] for _ in range(ndim)) <= bvec[ind])

        if cmat is not None:

            self._constraints += [cmat @ self._vars == dvec]
        
    def __call__(self, cvec, verbose=0):
        check_vector(cvec, name="cvec", dim=self._dim, types=INTS+FLOATS)

        prob = cp.Problem(cp.Minimize(cvec @ self._vars), self._constraints)

        dct = {}
        if self._solver is not None:
            dct['solver'] = self._solver

        prob.solve(verbose=verbose < 0, ** dct)

        status = prob.status
        print("status={}".format(status))

        if status == "infeasible":
            raise ValueError("The problem is infeasible")

        soln = self._vars.value
        if verbose > 0:
            print("Got a solution")
        if self._boolean:
            return soln.round().astype(np.int8)
        else:
            return soln

"""
Standard Frank-Wolfe
"""

from typing import Union, Tuple
import numpy as np
from .func import Function
from .frank_wolfe import FrankWolfe, PlainFrankWolfe
from .oracles import LinearMinimizationOracle
from .np_util import INTS, FLOATS


def plain(func: Function, lmo: LinearMinimizationOracle,
          n_iters: int = 100,
          delta: float = 1.0e-10,
          method: FrankWolfe = PlainFrankWolfe,
          trace: Union[None, int] = None,
          **args) -> Tuple[np.ndarray, float]:

    if not isinstance(func, Function):
        raise ValueError("func must be an instance of Function")

    if not isinstance(lmo, LinearMinimizationOracle):
        raise ValueError("lmo must be an instance of LinearMinimizationOracle")

    if func.degree != lmo.degree:
        raise ValueError("func and lmo must have the same degree")

    if not issubclass(method, FrankWolfe):
        raise ValueError("method must be a subclass of FrankWolfe")

    if not (isinstance(n_iters, INTS) and n_iters > 0):
        raise ValueError("n_iters must be a positive integer")

    if not (isinstance(delta, FLOATS) and delta > 0):
        raise ValueError("delta must be a positive real")

    if not(trace is None or (isinstance(trace, INTS) and trace > 0)):
        raise ValueError("trace, if not None, must be a nonnegative integer")

    verbose = args.get('verbose', 0)

    fw_iter = method(func, lmo, **args)

    xvec = fw_iter.xvec
    fval = func(xvec)

    for ind in range(n_iters):

        trace_it = trace is not None and (ind + 1) % trace == 0

        fw_iter(verbose=verbose if trace_it else 0)

        xnew = fw_iter.xvec
        vnew = func(xnew)

        vgap = abs(vnew - fval)

        if trace_it:
            xgap = np.linalg.norm(xnew - xvec)
            print(f"At iteration {ind + 1}, xgap={xgap}, vgap={vgap}")

        if vgap < delta:
            break

        xvec = xnew
        fval = vnew

    stats = fw_iter.stats
    if stats is not None:
        print("Stats={}".format(stats))
    return xvec, fval

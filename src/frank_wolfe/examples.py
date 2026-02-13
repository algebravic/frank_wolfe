"""
Examples of Frank Wolfe
"""

import numpy as np
import matplotlib.pyplot as plt
from .distance import DistanceFunction
from .convex_hull import ConvexHullOracle
from .frank_wolfe import PlainFrankWolfe, FrankWolfe

def first(n_iters = 100, method: FrankWolfe = PlainFrankWolfe):
    """
    Let $A = \{(-1,0),(1,0), (0,1)\}$, $C = \conv(A)$,
    and $f(x) = ||x||^2$.
    We start with $x^{(0)} = (0,1)$.
    """

    dfunc = DistanceFunction(np.zeros(2, dtype=float))
    body = ConvexHullOracle(np.array([[-1,0], [1,0], [0,1]]).astype(float).T)
    xvec = np.array([0,1]).astype(float)
    values = [(xvec, dfunc(xvec))]

    fw_iter = method(dfunc, body, init=xvec)

    for ind in range(n_iters):
        fw_iter()
        xvec = fw_iter.xvec
        values.append([xvec, dfunc(xvec)])
    return values

def quiver_plot(pts, **kwds):
    """
    Plot the succession of points with arrows
    """

    gpts = np.array(pts, dtype=float)
    dirs = np.diff(gpts, axis=0)
    return plt.quiver(gpts[: -1,  0], gpts[: -1, 1], dirs[:, 0], dirs[:, 1],
                      scale_units='xy', angles='xy', scale=1, **kwds)

def first_graph(n_iters = 100, method: FrankWolfe = PlainFrankWolfe, **kwds):
    """
    Get examples and plot them.
    """
    values = first(n_iters = n_iters, method = method)
    return quiver_plot([_[0] for _ in values], **kwds)

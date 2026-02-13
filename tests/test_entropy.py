"""
Test the binary entropy function
"""

import numpy as np
from .entropy_fw import BinaryEntropyFunction
import matplotlib.pyplot as plt

def test(dim, npoints=10, divisions=100):

    func = BinaryEntropyFunction(dim)

    points = np.random.random((npoints, dim))

    evals = np.linspace(0, 1, divisions).tolist()

    for ind in range(1, npoints):

        diff = points[ind] - points[0]
        gamma = func.line_search(points[0], diff, ub=1)
        grad = func.gradient(points[0] + gamma * diff)
        deriv = grad @ diff
        print("Iterations {}: gamma={}, derivative={}, gradient={}".format(ind, gamma, deriv, grad))
        values = [func(points[0] + _ * diff) for _ in evals]
        plt.plot(values)
        plt.show()

def binary_entropy(xval):

    if xval <=0 or xval >= 1:
        return 0.0

    return (xval * np.log(xval) + (1-xval) * np.log(1 - xval)) / np.log(2.0)
        
def plot_entropy(divisions=100):

    func = BinaryEntropyFunction(1)

    evals = np.linspace(0, 1, divisions)

    values = [func(np.array([_])) for _ in evals]
    # derivs = [func.gradient(np.array([_]))[0] for _ in evals]
    plt.plot(evals, values)
    # plt.plot(derivs)
    plt.show()

    lvalues = [binary_entropy(_) for _ in evals]
    plt.plot(evals, lvalues)
    plt.show()

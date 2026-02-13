"""
Use the copt package to solve optimization over the intersection of convex sets
given by a linear minimization oracle.

arguments to minimize_frank_wolfe:

gradient_function

"""

import copt as cp
from copt.frank_wolfe import minimize_frank_wolfe as mfw

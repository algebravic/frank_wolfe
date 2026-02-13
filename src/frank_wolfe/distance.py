"""
The quadratic distance function
"""

from .func import Function
from .np_util import check_array, check_vector, INTS, FLOATS


class DistanceFunction(Function):
    """
      Distance Function are the squared Euclidean distance to a point.
    """

    def __init__(self, point):

        ndim = check_array(point, name='point', dims=1, types=INTS+FLOATS)[0]

        self._point = point.copy()
        super().__init__(ndim)

    def __call__(self, xvec, ** params):

        check_vector(xvec, name='xvec', dim=self._deg, types=INTS+FLOATS)

        diff = xvec - self._point

        return (diff ** 2).sum()

    def gradient(self, xvec, ** params):

        check_vector(xvec, name='xvec', dim=self._deg, types=INTS+FLOATS)

        diff = xvec - self._point

        return 2 * diff

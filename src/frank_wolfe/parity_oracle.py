"""
Parity Oracles
"""

from typing import Union
import numpy as np
from .np_util import check_array, check_vector, INTS, FLOATS
from .oracles import LinearMinimizationOracle


class ParityOracle(LinearMinimizationOracle):

    def __init__(self, checks: np.ndarray,
                 syndrome: Union[None, np.ndarray] = None):
        """
        checks is an m by n 0/1 matrix, representing the linear
        subspace of B^n orthogonal to checks.
        """

        mdim, ndim = check_array(checks, name='checks', dims=2, types=INTS)
        if not ((checks == 0) | (check == 1)).all():
            raise ValueError("checks must be a 0/1 matrix")

        super().__init__(ndim)
        # turn m-bit quantities into integers in [0, 2^m-1]
        self._check = ((2 ** np.arange(mdim)).reshape((-1, 1))
                       * checks).sum(axis=0)
        if syndrome is None:
            self._syndrome = 0
        else:
            check_vector(syndrome, name='syndrome', dim=mdim, types=INTS)
            if not ((syndrome == 0) | (syndrome == 1)).all():
                raise ValueError("syndrome must be a 0/1 vector")
            self._syndrome = ((2 ** np.arange(mdim)) * syndrome).sum()

        self._dim = ndim
        self._size = 2 ** mdim

    def __call__(self, coeffs: np.ndarray, verbose: int = 0) -> np.ndarray:
        """
        Find arg min_x c^T, where x is a 0/1 vector in the code
        specified by a check matrix.
        """

        check_vector(coeffs, name="coeffs", dim=self._deg, types=INTS+FLOATS)

        # Use dynamic programming
        # The state is an element of {0,1}^m
        table = np.empty((2, self._size), dtype=np.float64)
        # table[0] is the current state
        # table[1] will be the state if we choose a 1 in that row
        table[0, :] = np.inf
        table[0, self._syndrome] = 0.0
        ptr = np.empty((self._dim, self,_size)), dtype=np.int8)
        for ind in np.arange(self._dim - 1, -1, -1):
            table[1] = table[0][self._check[ind] ^ np.arange(self._size)] + coeffs[ind]
            # The two columns of table are the two possibilities
            ptr[ind] = np.argmin(table, axis=0)
            table[0] = np.min(table, axis=0)
        # Now trace the path
        path = np.zeros(self._dim, dtype=np.int8)
        # We start at 0, since at the start there is an empty sum
        pos = 0
        for ind in range(self._dim):
            which = ptr[ind, pos]
            if which:
                pos ^= self._check[ind]
            path[ind] = which

        # sanity check
        if pos != self._syndrome:
            raise ValueError(f"Sanity check fails {pos} != {self.syndrome}")
        return path

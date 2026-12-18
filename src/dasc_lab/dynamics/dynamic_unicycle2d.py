import numpy as np
from math import cos, sin

from .dynamics_model import DynamicsModel


class DynamicUnicycle2D(DynamicsModel):
    """Class representing a system with Dynamic 2D Unicycle Dynamics."""

    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        X: [x, y, theta, v]^T
        U: [a, omega]^T
        """
        return np.vstack((x[3]*cos(x[2]), x[3]*sin(x[2]), u[1], u[0]))

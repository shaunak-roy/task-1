import numpy as np
from math import cos, sin

from .dynamics_model import DynamicsModel


class Unicycle2D(DynamicsModel):
    """Class representing a system with 2D Unicycle Dynamics."""

    def f(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """
        X: [x, y, theta]^T
        U: [v, omega]^T
        """
        return np.vstack((u[0]*cos(x[2]), u[0]*sin(x[2]), u[1]))

import numpy as np

from .linear import LinearDynamics


class DoubleIntegrator(LinearDynamics):
    """Class representing a generic double integrator."""

    def __init__(self, n: int):
        """Define the system matrices for an n-dimensional double integrator, and pass them to the constructor for the LinearSystem superclass."""
        n_zeros = np.zeros((n, n))
        n_eye = np.eye(n)

        A = np.hstack((np.vstack((n_zeros, n_zeros)), np.vstack((n_eye, n_zeros))))
        B = np.vstack((n_zeros, n_eye))
        super().__init__(A, B)

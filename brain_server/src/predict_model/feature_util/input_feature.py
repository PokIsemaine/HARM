import numpy as np


class InputFeature:
    FEATURE_LEN = 4

    def __init__(self, input_min: float, input_max: float, input_mean: float, exact: bool):
        self.input_min = input_min
        self.input_max = input_max
        self.input_mean = input_mean
        self.exact = exact
        self.feature_vector: np.ndarray = np.zeros(InputFeature.FEATURE_LEN, dtype=float)

    def encode(self) -> np.ndarray:
        """
        Encodes the input feature into a numpy array.
        """
        self.feature_vector = np.array(
            [self.input_min, self.input_max, self.input_mean, 1.0 if self.exact else 0.0], dtype=float
        )
        return self.feature_vector

    @property
    def vector(self) -> np.ndarray:
        return self.feature_vector

    @property
    def length(self) -> int:
        assert len(self.feature_vector) == self.FEATURE_LEN, "Feature vector length does not match expected length."
        return self.FEATURE_LEN

    def __repr__(self):
        return f"InputFeatureVector(input_min={self.input_min}, input_max={self.input_max}, input_mean={self.input_mean}, exact={self.exact})"

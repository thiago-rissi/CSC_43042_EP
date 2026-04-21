import numpy as np
from typing import Self
from abc import ABC, abstractmethod
import math
from sklearn.neighbors import NearestNeighbors


class Kernel(ABC):
    """A class for kernel density estimation, which also stores the cloud of points.
    Attributes:
        d: int                 -- dimension of the ambient space
        data: list[np.ndarray] -- list of coordinates of the points (each of dimension self.d)
    """

    def __init__(self: Self, d: int, data: list[np.ndarray]):
        self.d = d
        self.data = data

    @abstractmethod
    def density(self: Self, x: np.ndarray) -> float:
        pass


class Radial(Kernel):
    def __init__(self, d: int, data: list[np.ndarray], bandwidth: float):
        super().__init__(d, data)
        self.bandwidth = bandwidth

    @abstractmethod
    def volume(self: Self) -> float:
        pass

    @abstractmethod
    def profile(self: Self, t: float) -> float:
        pass

    def density(self: Self, x: np.ndarray) -> float:
        n = len(self.data)
        ckd = 1 / self.volume()
        constant = ckd / (n * self.bandwidth**self.d)
        sumup = np.sum(
            [
                self.profile(np.sum((x - point) ** 2) / self.bandwidth**2)
                for point in self.data
            ]
        )
        return constant * sumup


class Flat(Radial):
    def __init__(self, d: int, data: list[np.ndarray], bandwidth: float):
        super().__init__(d, data, bandwidth)

    def volume(self) -> float:
        return math.pi ** (self.d / 2) / math.gamma(self.d / 2 + 1)

    def profile(self: Self, t: float) -> float:
        return float(t <= 1)


class Gaussian(Radial):
    def __init__(self, d: int, data: list[np.ndarray], bandwidth: float):
        super().__init__(d, data, bandwidth)

    def volume(self) -> float:
        return (2 * math.pi) ** (self.d / 2)

    def profile(self: Self, t: float) -> float:
        return math.exp(-t / 2)

    def guess_bandwidth(self: Self) -> None:
        n = len(self.data)
        mean = np.mean(self.data, axis=0)
        std = np.sqrt(
            np.sum([np.sum((point - mean) ** 2) for point in self.data]) / (n - 1)
        )
        self.bandwidth = ((n * (self.d + 2)) / 4) ** (-1 / (self.d + 4)) * std


class Knn(Kernel):
    """A class for kernel density estimation with k-Nearest Neighbors
       derived from Kernel.
    Attributes not already in Kernel:
        k: int      -- parameter for k-NN
        V: float    -- "volume" constant appearing in density
        neigh:    sklearn.neighbors.NearestNeighbors   -- data structure and methods for efficient k-NN computations
    """

    def __init__(self: Self, d: int, data: list[np.ndarray], k: int, V: float):
        super().__init__(d, data)
        self.k, self.V = k, V
        self.neigh = NearestNeighbors(n_neighbors=self.k)
        self.fit_knn()

    def fit_knn(self):
        """Computes the inner data structure according to the data points."""
        self.neigh.fit(np.array(self.data))

    def knn(self, x: np.ndarray, vk: int):
        """The vk nearest-neighbors (vk can be different from self.k)."""
        return [
            np.array(self.data[i])
            for i in self.neigh.kneighbors([x], n_neighbors=vk)[1][0]
        ]

    def k_dist_knn(self, x: np.ndarray, vk: int) -> float:
        """The distance to vk-th nearest-neighbor."""
        return self.neigh.kneighbors([x], n_neighbors=vk)[0][0][vk - 1]

    def density(self: Self, x: np.ndarray) -> float:
        n = len(self.data)
        dk = self.k_dist_knn(x, self.k)
        return self.k / (2 * n * self.V * dk)

    def meanshift(self: Self, k: int) -> None:
        self.data = [np.mean(self.knn(point, k), axis=0) for point in self.data]

from sklearn.neighbors import KDTree
import numpy as np

from TD.classification import Classification
from TD.dataset import Dataset


class KnnClassification(Classification):
    """A k-NN classifier.

    Attributes:
        k: int          -- the number of nearest neighbors to use for classification
        kd_tree: KDTree -- the kd-tree used for computing shortest distances quickly
    """

    def __init__(self, k: int, dataset: Dataset, col_class: int):
        super().__init__(dataset, col_class)
        data = np.delete(dataset.instances, col_class, 1)
        self.k = k
        self.kd_tree = KDTree(data=data)

    def estimate(self, x: np.ndarray, threshold: float = 0.5) -> int:
        """Classify data point x for the given threshold."""
        if x.ndim:
            x = x.reshape(1, -1)

        _, knns = self.kd_tree.query(x, k=self.k)

        sum = np.sum(
            [self.dataset.instances[data_id][self.col_class] for data_id in knns[0]]
        )
        p_hat = sum / self.k
        return int(p_hat > threshold)

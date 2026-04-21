import numpy as np
import random


class Point:
    """A point in a dataset.

    Attributes:
        d: int             -- dimension of the ambient space
        coords: np.ndarray -- coordinates of the point
        label: int = 0     -- label of the cluster the point is assigned to
    """

    def __init__(self, d: int):
        assert d > 0, "The dimension needs to be positive."
        self.d = d
        self.coords = np.zeros(d)
        self.label = 0

    def update_coords(self, new_coords: np.ndarray) -> None:
        """Copy the values of new_coords to coords."""
        self.coords = np.copy(new_coords)

    def squared_dist(self, other) -> float:
        """The square of the Euclidean distance to other."""
        return np.sum((self.coords - other.coords) ** 2)


class Cloud:
    """A cloud of points for the k-means algorithm.

    Data attributes:
    - d: int              -- dimension of the ambient space
    - points: list[Point] -- list of points
    - k: int              -- number of centers
    - centers: np.ndarray -- array of centers
    """

    def __init__(self, d: int, k: int):
        self.d = d
        self.k = k
        self.points = []
        self.centers = np.array([Point(d) for _ in range(self.k)])

    def add_point(self, p: Point, label: int) -> None:
        """Copy p to the cloud, in cluster label."""
        new_point = Point(self.d)
        new_point.update_coords(p.coords)
        self.points.append(new_point)
        self.points[-1].label = label

    def intracluster_variance(self) -> float:
        sum = 0.0
        for point in self.points:
            sum += point.squared_dist(self.centers[point.label])

        return sum / len(self.points)

    def set_voronoi_labels(self) -> int:
        num_changes = 0
        changed: bool = False
        for point in self.points:
            label = point.label
            dist = point.squared_dist(self.centers[label])
            changed = False
            for i, center in enumerate(self.centers):
                new_dist = point.squared_dist(center)
                if new_dist < dist:
                    point.label = i
                    changed = True

            if changed:
                num_changes += 1

        return num_changes

    def set_centroid_centers(self) -> None:
        new_centers = np.array([Point(self.d) for _ in range(self.k)])
        num_points = np.zeros(len(new_centers))

        for point in self.points:
            label = point.label
            center = new_centers[label]
            new_coords = center.coords + point.coords
            center.update_coords(new_coords)
            num_points[label] += 1

        for j in range(self.k):
            len_cluster = num_points[j]

            if len_cluster > 0:
                new_centers[j].update_coords(new_centers[j].coords / float(len_cluster))
            else:
                new_centers[j].update_coords(self.centers[j].coords)

        self.centers = np.copy(new_centers)

    def init_random_partition(self) -> None:
        for point in self.points:
            random_cluster = random.randrange(self.k)
            point.label = random_cluster

        self.set_centroid_centers()

    def lloyd(self) -> None:
        """Lloyd’s algorithm.
        Assumes the clusters have already been initialized somehow.
        """
        var = np.inf
        new_var = self.intracluster_variance()
        while new_var < var:
            self.set_voronoi_labels()
            self.set_centroid_centers()
            var = new_var
            new_var = self.intracluster_variance()

    def init_forgy(self) -> None:
        """Forgy's initialization: distinct centers are sampled
        uniformly at random from the points of the cloud.
        """
        points = list(self.points)
        for j in range(self.k):
            random_center = random.choice(points)
            points.remove(random_center)
            self.centers[j].update_coords(random_center.coords)

    def init_plusplus(self) -> None:
        c1 = random.choice(self.points)
        self.centers[0].update_coords(c1.coords)
        ids = list(range(len(self.points)))

        for i in range(1, self.k):
            den = 0
            probabilities = np.zeros(len(self.points))
            centers_slice = self.centers[:i]

            for point in self.points:
                den += min([point.squared_dist(center) for center in centers_slice])

            for j, point in enumerate(self.points):
                probabilities[j] = (
                    min([point.squared_dist(center) for center in centers_slice]) / den
                )

            random_idx = np.random.choice(ids, 1, p=probabilities)[0]
            self.centers[i].update_coords(self.points[random_idx].coords)

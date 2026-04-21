#! /usr/bin/env python3
import sys
from TD.kernels import *
import numpy as np
import bisect
import unittest
from scipy.stats import norm, uniform
from scipy.integrate import quad
from scipy.stats import multivariate_normal
from scipy.integrate import dblquad
from sklearn.neighbors import KernelDensity


"""
Annotations used for the autograder.

[START-AUTOGRADER-ANNOTATION]
{
  "total" : 5,
  "names" : [
      "kernels.py::test_radial",
      "kernels.py::test_flat",
      "kernels.py::test_gaussian",
      "kernels.py::test_knn",
      "kernels.py::test_meanshift"
  ],
  "points" : [20, 20, 20, 20, 20]
}
[END-AUTOGRADER-ANNOTATION]
"""


class Grader(unittest.TestCase):

    class Radtest(Radial):
        def volume(self) -> float:
            return len(self.data)

        def profile(self, t: float) -> float:
            return t

    def test_radial(self):
        mycloud = [
            np.array([1.0, 2.0]),
            np.array([3.0, 4.0]),
            np.array([0.0, -1.0]),
            np.array([3.0, 7.0]),
            np.array([10.0, -2.0]),
        ]

        r = self.Radtest(2, mycloud, 0.42)

        p = np.array([0.0, 0.0])
        self.assertAlmostEqual(r.density(p), 248.09621505, msg="radial-density")

        p = np.array([42.0, -1.0])
        self.assertAlmostEqual(r.density(p), 9782.4466143222, msg="radial-density")

        p = np.array([-3.0, 1.0])
        self.assertAlmostEqual(r.density(p), 417.77860048025, msg="radial-density")

        p = np.array([3.0, 3.0])
        self.assertAlmostEqual(r.density(p), 155.54218664034, msg="radial-density")

        self.assertTrue(
            issubclass(Radial, Kernel), msg="Radial should be inherited from Kernel"
        )

    def test_flat(self):
        ker = Flat(7, [], 5.00)
        self.assertAlmostEqual(ker.volume(), 4.72476597033)
        self.assertAlmostEqual(ker.profile(0.5), 1.0)
        self.assertAlmostEqual(ker.profile(1.5), 0.0)
        self.assertAlmostEqual(ker.profile(2.5), 0.0)
        self.assertAlmostEqual(ker.profile(0.0), 1.0)
        self.assertAlmostEqual(ker.profile(0.999), 1.0)
        self.assertTrue(
            issubclass(Flat, Radial), msg="Flat should be inherited from Radial"
        )

    def test_gaussian(self):
        mycloud = [
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
            np.array([0.0, -2.0, 3.0, 11.0, -5.0, 6.0, 3.0]),
        ]
        ker = Gaussian(7, mycloud, 5.00)
        self.assertAlmostEqual(ker.volume(), 621.7696785429)
        self.assertAlmostEqual(ker.profile(0.5), 0.778800783071)
        self.assertAlmostEqual(ker.profile(1.5), 0.472366552741)
        self.assertAlmostEqual(ker.profile(2.5), 0.286504796860)
        self.assertAlmostEqual(ker.profile(5.0), 0.08208499862)

        p = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(ker.density(p) / 1.9546911479e-9, 1.0, places=4)

        p = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(ker.density(p) / 7.99962e-10, 1.0, places=4)
        p3 = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
        ker.guess_bandwidth()
        self.assertAlmostEqual(ker.bandwidth / 8.320276142, 1.0, places=4)
        self.assertTrue(
            issubclass(Gaussian, Radial), msg="Gaussian should be inherited from Radial"
        )

    def test_knn(self):
        mycloud = [np.array([0.0, 0.0]), np.array([1.0, 1.0])]
        myknn = Knn(2, mycloud, 3, 1.0)
        p = np.array([0.0, 1.0])
        print(myknn.k_dist_knn(p, 1))

        p = np.array([0.0, 0.5])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 1), 0.5, places=4)
        p = np.array([0.5, 0.5])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 1), 0.70710678, places=4)
        p = np.array([2.0, 2.0])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 1), 1.414213562, places=4)
        p = np.array([4.0, 1.0])
        myknn.data.append(p.copy())
        p = np.array([2.0, 3.0])
        myknn.data.append(p.copy())
        myknn.fit_knn()
        self.assertAlmostEqual(myknn.density(p), 0.1325825214724776, places=4)
        p = np.array([2.0, 2.0])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 2), 1.414213562, places=4)
        self.assertAlmostEqual(myknn.density(p), 0.16770509831248423, places=4)
        p = np.array([2.0, 0.0])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 2), 2.0, places=4)
        p = np.array([2.0, 0.0])
        self.assertAlmostEqual(myknn.k_dist_knn(p, 3), 2.2360679774, places=4)
        self.assertAlmostEqual(myknn.density(p), 0.16770509831248423, places=4)

        self.assertTrue(
            issubclass(Knn, Kernel), msg="Knn should be inherited from Kernel"
        )

    def test_meanshift(self):
        myrawdata = np.loadtxt("csv/normal.csv", delimiter=" ", dtype=float)
        myknn = Knn(2, myrawdata, 3, 1.0)
        myknn.meanshift(3)
        self.assertAlmostEqual(myknn.data[0][0], -0.742035, places=4)
        self.assertAlmostEqual(myknn.data[0][1], 1.09605, places=4)
        self.assertAlmostEqual(myknn.data[1][0], 0.025417, places=4)
        self.assertAlmostEqual(myknn.data[1][1], 0.1229, places=4)
        self.assertAlmostEqual(myknn.data[2][0], 0.845654, places=4)
        self.assertAlmostEqual(myknn.data[2][1], -0.97052, places=4)
        self.assertAlmostEqual(myknn.data[3][0], 0.04139, places=4)
        self.assertAlmostEqual(myknn.data[3][1], 0.921662, places=4)
        self.assertAlmostEqual(myknn.data[4][0], 0.00173367, places=4)
        self.assertAlmostEqual(myknn.data[4][1], -0.848124, places=4)
        self.assertAlmostEqual(myknn.data[100][0], 0.663376, places=4)
        self.assertAlmostEqual(myknn.data[100][1], 0.107646, places=4)


def print_help():
    print(
        "./grader script. Usage: ./grader.py test_number, e.g., ./grader.py 1 for the 1st exercise."
    )
    print("N.B.: ./grader.py 0 runs all tests.")
    print(f"You provided {sys.argv}.")
    exit(1)


def suite(test_nb):
    suite = unittest.TestSuite()
    test_name = [
        "test_radial",
        "test_flat",
        "test_gaussian",
        "test_knn",
        "test_meanshift",
    ]

    if test_nb > 0:
        suite.addTest(Grader(test_name[test_nb - 1]))
    else:
        for name in test_name:
            suite.addTest(Grader(name))

    return suite


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print_help()
    try:
        test_nb = int(sys.argv[1])
    except ValueError as e:
        print(
            f"You probably didn't pass an int to ./grader.py: passed {sys.argv[1]}; error {e}"
        )
        exit(1)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite(test_nb))

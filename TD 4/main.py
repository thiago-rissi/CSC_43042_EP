import numpy as np
from TD.kernels import Knn

if __name__ == "__main__":
    mydata = np.loadtxt("csv/galaxies_3D-short.xyz", delimiter=" ", dtype=float)
    myknn = Knn(3, mydata, 10, 1.0)

    for i in range(4):
        myknn.meanshift(10)

    np.savetxt(
        "csv/galaxies_3D-short-afterMeanshift.xyz", np.array(myknn.data), delimiter=" "
    )

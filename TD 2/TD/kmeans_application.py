import numpy as np


def my_parametrization(d: int, nb_samples: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Set empirically determined initial parameters for $k$-means."""
    nb_clusters = 3
    # my_labels = np.random.randint(0, 3, nb_samples)
    # my_labels = np.zeros(nb_samples, dtype=int)
    # my_center_coords = [np.zeros(d) for _ in range(nb_clusters)]
    my_labels = np.ones(nb_samples, dtype=int)
    my_center_coords = [
        np.array(
            [
                0.45719977,
                0.53246052,
                0.61036632,
                -0.08336896,
                0.03972536,
                0.53120883,
                0.47009528,
                0.27126591,
                0.48445108,
                -0.05091485,
                0.93288253,
                0.43006004,
                0.61003508,
                0.53797529,
                0.98775822,
                0.94681807,
                0.41514941,
                1.05455843,
                0.41264609,
                0.51090501,
            ]
        ),
        np.array(
            [
                0.03812822,
                -0.0308654,
                0.94626737,
                1.00755727,
                -0.00518531,
                1.08747311,
                0.97837624,
                -0.12981562,
                1.03271359,
                0.99366242,
                -0.07641653,
                -0.06433901,
                0.03139412,
                -0.00463586,
                -0.1673497,
                0.97767635,
                0.02728934,
                0.99264645,
                -0.09135085,
                -0.042295,
            ]
        ),
        np.array(
            [
                0.96904169,
                0.89541223,
                0.03521476,
                0.07684778,
                0.94351967,
                1.04095678,
                1.15731861,
                0.07533036,
                -0.09597554,
                -0.04892447,
                -0.08737635,
                0.0908033,
                1.05405972,
                0.02903915,
                -0.0045319,
                -0.09330037,
                1.05770847,
                0.15009481,
                0.8960902,
                0.92970941,
            ]
        ),
    ]

    return (nb_clusters, my_labels, my_center_coords)

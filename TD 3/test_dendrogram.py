from TD.pointcloud import Point, Cloud
from TD.graph import graph_from_cloud, graph_from_matrix
from TD.clustering import *
import sys
import time
import random

def print_point(d: Dendrogram, i: int) -> None:
    print(f'{i} ({d.node_name(i)})')

def trace_find(d: Dendrogram, i) -> int:
    s = f'{d.rank[i]}, {i} ({d.node_name(i)}), '
    p = d.parent[i]
    if p != -1:
        s += f'{p} ({d.node_name(p)}), '
    print(s)

    if p == -1:
        return i
    return trace_find(d, p)    

def load_cloud_from_file(infile):
    """Load a point cloud from a file object (already opened for reading)."""
    c = Cloud()
    _ = infile.readline()  # Throw away header
    for line in infile:
        parts = line.split(',')
        coords = [float(x) for x in parts[:-1]]
        name = parts[-1].strip()
        c.add_point(Point(name, coords))
    return c

def graph_from_matrix_file(infile):
    """Construct the graph specified by the given file object
    (already opened for reading):
    - the first line in the file is the number n of nodes;
    - the next n lines give the node names;
    - the following n lines are the rows of the distance matrix
      (n entries per line, comma-separated).
    """
    # with open(filename, "r") as infile:
    n = int(infile.readline())
    node_names = [infile.readline().strip() for _ in range(n)]
    dist_matrix = [[float(x) for x in line.split(",")] for line in infile]
    return graph_from_matrix(node_names, dist_matrix)


if __name__ == '__main__':
    print(f'== argv has {len(sys.argv)} elements')
    if len(sys.argv) < 2:
        print(f'Usage (clouds):')
        print(f'{sys.argv[0]} <filename>')
        print(f'Example: {sys.argv[0]} ./csv/iris.csv')
        print('\n')
        print(f'Usage (distance matrix):')
        print(f'{sys.argv[0]} <filename>')
        print(f'Example: {sys.argv[0]} ./csv/languages.csv')
        exit(0)
    filename = sys.argv[1]

    with open(filename, 'r') as infile:
        # peek at first line to guess file type:
        first_line = infile.readline().strip()
        # Move back to start of file:
        infile.seek(0)
        if first_line.isdigit():
            g = graph_from_matrix_file(infile)
        else:
            c = load_cloud_from_file(infile)
            g = graph_from_cloud(c)
        n = g.node_count()
        print(f'Loaded {n} nodes and {g.edge_count()} edges from {sys.argv[1]}')

        start = time.perf_counter()
        d = Dendrogram(g)
        d.build()
        finish = time.perf_counter()
        print(f'Execution time: {finish-start}')

        print(f'Dendrogram height:\t{d.get_dendrogram_height()}')
        print('(For iris.data, height should be 0.820061)')

        print(f'Printing traces to root from 10 random points...')
        print(f'Rank, point, parent, height')
        for _ in range(10):
            node = random.randint(0, n - 1)
            trace_find(d, node)
            print()

        eps = 0.01
        print(f'Looking for significant heights (up to {eps})... ',
              end='')
        d.find_heights(eps)
        print('\tdone')
        count = len(d.significant_heights)
        print(f'Found {count} significant heights (up to {eps}):')
        print(' '.join(str(h) for h in d.significant_heights))

        print('Printing clusters at significant heights')
        for (i, h_i) in enumerate(d.significant_heights):
            d.clear_clusters()
            d.set_clusters(h_i)
            print(f'{d.count_ns_clusters()} non-singleton cluster'
                  f'{"s" if d.count_ns_clusters() > 1 else ""}'
                  f' found at height {h_i}')
            d.print_clusters()
            print(d)
            print()


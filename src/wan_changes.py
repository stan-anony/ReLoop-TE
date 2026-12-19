import random


def inject_link_failures_by_zero_capacity(graph, num_failures=1, seed=42):
    """Randomly set the capacity of selected directed links to zero to simulate failures.

    Args:
        graph (networkx.Graph): Original network topology.
        num_failures (int): Number of directed links to fail.
        seed (int): Random seed.

    Returns:
        tuple: (modified graph, list of failed link tuples).
    """
    rng = random.Random(seed)
    edges = list(graph.edges())
    failed_links = rng.sample(edges, num_failures)

    for u, v in failed_links:
        graph[u][v]['capacity'] = 0

    return graph, failed_links

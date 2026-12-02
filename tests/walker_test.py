from unittest.mock import patch

import networkx as nx

from ge.walker import RandomWalker


def test_every_walk_transition_uses_a_cached_graph_edge():
    graph = nx.path_graph(12)
    walker = RandomWalker(graph)
    with patch.object(graph, "neighbors", wraps=graph.neighbors) as neighbors:
        walks = walker.simulate_walks(num_walks=4, walk_length=9,
                                      workers=1, seed=19)

    assert neighbors.call_count == 0
    assert any(len(walk) > 1 for walk in walks)
    for walk in walks:
        for source, target in zip(walk, walk[1:]):
            assert graph.has_edge(source, target)
            assert target in walker.neighbors[source]


def test_random_walks_are_reproducible_for_a_fixed_seed():
    graph = nx.cycle_graph(15)
    walker = RandomWalker(graph)
    first = walker.simulate_walks(num_walks=5, walk_length=10,
                                  workers=1, seed=2718)
    second = walker.simulate_walks(num_walks=5, walk_length=10,
                                   workers=1, seed=2718)
    assert first == second

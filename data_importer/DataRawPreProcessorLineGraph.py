import random

import networkx as nx
import progressbar


class DataRawPreProcessorLineGraph:
    """
    - Transforms networks into line graphs
    - All node data is propagated to all outgoing edges
    """

    def __call__(self, data_in):
        """
        - Transforms all networks into line graphs (edges become nodes)
        - All node data is propagated to all outgoing edges

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        print("DataRawPreProcessorLineGraph: Starting line graph conversion")

        data_out = []

        for index, graph in progressbar.progressbar(data_in):

            # First go through all nodes
            new_edge_attributes = {}
            for node in graph.nodes:
                outgoing_edges = graph.out_edges(node)
                for outgoing_edge in outgoing_edges:
                    new_edge_attributes[outgoing_edge] = graph.nodes[node]

                    new_x_coord = (graph.nodes[node]["x_coord"] + graph.nodes[outgoing_edge[1]]["x_coord"])/2.0
                    new_y_coord = (graph.nodes[node]["y_coord"] + graph.nodes[outgoing_edge[1]]["y_coord"]) / 2.0

                    # TODO: override x_coord and y_coord with middle of the connecting nodes for vis purposes
                    # TODO: something wrong here
                    # Add offset to make visualization easier
                    offset_x = random.uniform(-200, 200)
                    offset_y = random.uniform(-200, 200)

                    new_edge_attributes[outgoing_edge]["x_coord"] = new_x_coord + offset_x
                    new_edge_attributes[outgoing_edge]["y_coord"] = new_y_coord + offset_y

            # Then through all edges
            for edge in graph.edges:
                new_edge_attributes[edge].update(graph.edges[edge])

            assert set(new_edge_attributes.keys()) == set(graph.edges.keys()), \
                "DataRawPreProcessorLineGraph: graph attributes not converted"

            # TODO: something is wrong with attribute passing

            # Convert to line graph
            new_graph = nx.generators.line_graph(graph, nx.DiGraph)

            # add attributes
            nx.set_node_attributes(new_graph, new_edge_attributes)

            # Add to output
            data_out.append((index, new_graph))

        return data_out




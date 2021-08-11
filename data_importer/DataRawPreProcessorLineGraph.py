import random
import networkx as nx
import progressbar


class DataRawPreProcessorLineGraph:
    """
    - Transforms networks into line graphs
    - All node data is propagated to all outgoing edges
    """

    def __init__(self, coord_offset=(200, 200)):
        """
        :param coord_offset: How much should parallel nodes be set apart for vis purposes. (x_offset, y_offset)
        """
        self.coord_offset = coord_offset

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
                    # Pass node attributes to outgoing edge attributes
                    new_edge_attributes[outgoing_edge] = graph.nodes[node].copy()

                    # Override x_coord and y_coord with middle of the connecting nodes for vis purposes
                    new_x_coord = (graph.nodes[node]["x_coord"] + graph.nodes[outgoing_edge[1]]["x_coord"])/2.0
                    new_y_coord = (graph.nodes[node]["y_coord"] + graph.nodes[outgoing_edge[1]]["y_coord"]) / 2.0
                    # Add offset to make visualization easier
                    if outgoing_edge[0] > outgoing_edge[1]:
                        offset_x = -self.coord_offset[0]
                        offset_y = self.coord_offset[1]
                    else:
                        offset_x = self.coord_offset[0]
                        offset_y = -self.coord_offset[1]
                    new_edge_attributes[outgoing_edge]["x_coord"] = new_x_coord + offset_x
                    new_edge_attributes[outgoing_edge]["y_coord"] = new_y_coord + offset_y

            # Then through all edges
            for edge in graph.edges:
                new_edge_attributes[edge].update(graph.edges[edge])

            assert set(new_edge_attributes.keys()) == set(graph.edges.keys()), \
                "DataRawPreProcessorLineGraph: graph attributes not converted"

            # Convert to line graph
            new_graph = nx.generators.line_graph(graph, nx.DiGraph)

            # add attributes
            nx.set_node_attributes(new_graph, new_edge_attributes)

            # Add to output
            data_out.append((index, new_graph))

        return data_out




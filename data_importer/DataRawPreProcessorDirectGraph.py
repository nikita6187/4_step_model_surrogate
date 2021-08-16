import networkx as nx
import progressbar
import copy


class DataRawPreProcessorDirectGraph:
    """
    Converts all edges to nodes, and add attributes to nodes/edges to be consistent.
    """

    def __init__(self,  default_node_attributes, default_edge_attributes, coord_offset=(0.01, 0.01)):
        """
        :param coord_offset: How much should parallel nodes be set apart for vis purposes. (x_offset, y_offset)
        :param default_node_attributes: Default node values to give to the attributes that nodes don't have
        :param default_edge_attributes: Default edge attributes to give to the attributes that edges don't have
        """
        self.coord_offset = coord_offset
        self.default_node_attributes = default_node_attributes
        self.default_edge_attributes = default_edge_attributes

    def __call__(self, data_in):
        """
        Converts all edges to nodes, and add attributes to nodes/edges to be consistent.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        print("DataRawPreProcessorDirectGraph: Starting direct graph conversion")

        for index, graph in progressbar.progressbar(data_in):

            node_check_attrs = set()

            # TODO: first update all node attributes
            for node in graph.nodes:
                graph.nodes[node].update(self.default_node_attributes)
                node_check_attrs = node_check_attrs.union(set(graph.nodes[node].keys()))

            # TODO: update all edge attributes
            # Then through all edges
            for edge in graph.edges:
                graph.edges[edge].update(self.default_edge_attributes)

                # TODO: assert that attributes are equal
                assert set(graph.edges[edge].keys()) == node_check_attrs, \
                    "DataRawPreProcessorDirectGraph: Edge and node attrs don't match"

            graph_node_index = max(graph.nodes) + 1
            edges_to_remove = copy.deepcopy(list(graph.edges.keys()))
            edges_to_add = []
            edge_keys_to_iterate = copy.deepcopy(list(graph.edges.keys()))

            for edge in edge_keys_to_iterate:

                # TODO: create for each edge a new node
                graph.add_node(graph_node_index, **graph.edges[edge])

                # TODO: for each new node generated from edges add coordinates
                u, v = edge
                new_x_coord = (graph.nodes[u]["x_coord"] + graph.nodes[v]["x_coord"]) / 2.0
                new_y_coord = (graph.nodes[u]["y_coord"] + graph.nodes[v]["y_coord"]) / 2.0
                # Add offset to make visualization easier
                if u > v:
                    offset_x = -self.coord_offset[0]
                    offset_y = self.coord_offset[1]
                else:
                    offset_x = self.coord_offset[0]
                    offset_y = -self.coord_offset[1]
                graph.nodes[graph_node_index]["x_coord"] = new_x_coord + offset_x
                graph.nodes[graph_node_index]["y_coord"] = new_y_coord + offset_y

                # TODO: add new links
                edges_to_add.extend([(u, graph_node_index), (graph_node_index, v)])

                # TODO: add in old edge information
                graph.nodes[graph_node_index]["original_edge"] = [u, v]

                # TODO: manage indexing
                graph_node_index += 1

            # TODO: remove old links
            graph.remove_edges_from(edges_to_remove)

            # TODO: add in links
            graph.add_edges_from(edges_to_add)

            # TODO: check that everything works correctly

        return data_in




import networkx as nx


class DataRawPreProcessorRemoveAttributes:
    """
    Removes node and edge attributes.
    """

    def __init__(self, node_attributes_to_remove=None, edge_attributes_to_remove=None):
        """
        Specify which attributes to remove.
        :param node_attributes_to_remove: List of string names of node attributes that should be removed.
        :param edge_attributes_to_remove: List of string names of edge attributes that should be removed.
        """
        self.node_attributes_to_remove = node_attributes_to_remove
        self.edge_attributes_to_remove = edge_attributes_to_remove

    def __call__(self, data_in):
        """
        Removes specified node and edge attributes.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        if self.node_attributes_to_remove is not None:
            for idx, graph in data_in:
                for node in graph.nodes:
                    for att in self.node_attributes_to_remove:
                        del graph.nodes[node][att]

        if self.edge_attributes_to_remove is not None:
            for idx, graph in data_in:
                for edge in graph.edges:
                    for att in self.edge_attributes_to_remove:
                        del graph.edges[edge][att]

        return data_in




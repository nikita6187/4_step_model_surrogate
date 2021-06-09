import networkx as nx
import numpy as np


class DataNumpyConverter:
    """
    - Converts the Networkx objects into numpy arrays
    - Splits data into input and output objects
    """
    def __init__(self, output_attributes):
        self.output_attributes = output_attributes

    def convert_networkx_to_numpy(self, dataset_in):
        """
        Converts the Networkx objects into numpy arrays.
        NOTE: it discards all edge information, and only takes node information into account. All node features are used
        as input.
        :param dataset_in: List of networkx digraphs, each a single training sample.
        :return: dataset_input_graph, dataset_output #TODO: finish this specification
        """

        dataset_input_adjacency = []
        dataset_input_node_features = []
        dataset_output_node_targets = []

        for network in dataset_in:

            # Get order of nodes for adjacency matrix
            node_order = sorted(network.nodes())

            # Get adjacency matrix
            curr_adj = nx.convert_matrix.to_numpy_array(network, nodelist=node_order, weight=1)
            dataset_input_adjacency.append(curr_adj)

            # Get node input features
            curr_input_features = []
            feature_order = sorted(list(network.nodes[list(network.nodes)[0]].keys()))  # Used for feature order

            for node in network.nodes:

                # First check feature order
                curr_feature_order = sorted(list(network.nodes[node].keys()))
                assert curr_feature_order == feature_order, "Data Numpy Converter: Feature ordering not same. " \
                                                            "Check iteration!"

                # TODO: get node input features in correct order (excluding output features)

                # TODO: get node output features in correct order

                # TODO: export correctly








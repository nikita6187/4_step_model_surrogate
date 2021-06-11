import networkx as nx


class DataRawPreProcessorBase:
    """
    - Base class
    - Does processing of networkx objects (e.g. converting to line graphs)
    - Takes as input list of networkx graph and outputs a list of networkx graphs
        - A number of pre-pocessors can be stacked
    """

    def process_data(self, data_in):
        """
        Processes final data before sending into training.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        """

        raise NotImplementedError("DataRawPreProcessorBase: Not implemented")




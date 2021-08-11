import numpy as np


class DataFinalProcessorBase:
    """
    - Base class
    - Takes numpy List of networks as input and outputs numpy List of networks
    - Does e.g. normalization
    - Can also be stacked arbitrarily
    """

    def __call__(self, data_in):
        """
        Processes final data before sending into training.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        raise NotImplementedError("DataRawPreProcessorBase: Not implemented")






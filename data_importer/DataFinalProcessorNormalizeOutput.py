import numpy as np
from data_importer.DataFinalProcessorBase import DataFinalProcessorBase


class DataFinalProcessorNormalizeOutput(DataFinalProcessorBase):
    """
    Normalizes provided dimension to be between 0 and 1.
    """

    def __init__(self, dim_to_normalize):
        self.dim_to_normalize = dim_to_normalize
        self.min = None
        self.max = None

    def __call__(self, data_in):
        """
        Normalizes provided output dimension to be between 0 and 1.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        print("Normalizing outputs")

        data_in_n = [x[3] for x in data_in]

        data_flat = np.concatenate(data_in_n, axis=0)
        self.min = np.min(data_flat[:, self.dim_to_normalize])
        self.max = np.max(data_flat[:, self.dim_to_normalize])

        data_out = [x - self.min for x in data_in_n]
        data_out = [x / (self.max - self.min) for x in data_out]

        data_out = [(data_in[idx][0], data_in[idx][1], data_in[idx][2], data_out[idx], data_in[idx][4])
                    for idx in range(len(data_in))]

        return data_out










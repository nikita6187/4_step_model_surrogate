import numpy as np


class DataFinalProcessorStandardizeInputs:
    """
    - Standardizes data to be 0 mean and 1 std
    - Takes numpy List of networks as input and outputs numpy List of networks
    """
    def __init__(self):
        self.mean = None
        self.std = None


    def __call__(self, data_in):
        """
        Standardizes data to be 0 mean and 1 std

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        """

        data_in_n = [x[2] for x in data_in]

        # TODO: do not flatten but keep the last dimension
        data_flat = np.concatenate(data_in_n).flatten()

        self.mean = np.mean(data_flat)
        self.std = np.std(data_flat)

        data_out = [x - self.mean for x in data_in_n]   # TODO: check that dim is done correctly
        data_out = [x/self.std for x in data_out]   # TODO: check that dim is done correctly

        data_out = [(data_in[idx][0], data_in[idx][1], data_out[idx], data_in[idx][3]) for idx in range(len(data_in))]

        # TODO: debug this

        return data_out






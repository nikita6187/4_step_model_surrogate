import numpy as np
import matplotlib.pyplot as plt


class DataFinalProcessorStandardizeInputs:
    """
    - Standardizes data to be 0 mean and 1 std
    - Takes numpy List of networks as input and outputs numpy List of networks
    """
    def __init__(self):
        self.mean = None
        self.std = None

    def __call__(self, data_in, plot_data=False):
        """
        Standardizes data to be 0 mean and 1 std.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        :param plot_data: True or false to plot each dimension in a histogram.

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        """

        data_in_n = [x[2] for x in data_in]

        data_flat = np.concatenate(data_in_n, axis=0)

        self.mean = np.mean(data_flat, axis=0, keepdims=True)
        self.std = np.std(data_flat, axis=0, keepdims=True)

        if plot_data:
            for i in range(data_flat.shape[1]):
                plt.title("Dimension: " + str(i))
                plt.hist(data_flat[:, i])
                plt.show()

        data_out = [x - self.mean for x in data_in_n]
        data_out = [x/self.std for x in data_out]

        data_out = [(data_in[idx][0], data_in[idx][1], data_out[idx], data_in[idx][3]) for idx in range(len(data_in))]



        return data_out






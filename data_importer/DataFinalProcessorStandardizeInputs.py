import numpy as np
import matplotlib.pyplot as plt


class DataFinalProcessorStandardizeInputs:
    """
    - Standardizes data to be 0 mean and 1 std
    - Takes numpy List of networks as input and outputs numpy List of networks
    """
    def __init__(self, dims_to_use):
        """

        :param dims_to_use: List of ints of which dims to normalize.
        """
        self.mean = None
        self.std = None
        self.dims_to_use = dims_to_use

    def __call__(self, data_in, plot_data=False):
        """
        Standardizes data to be 0 mean and 1 std.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        :param plot_data: True or false to plot each dimension in a histogram.

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        print("Standardizing inputs")

        data_in_n = [x[2] for x in data_in]

        data_flat = np.concatenate(data_in_n, axis=0)

        self.mean = np.mean(data_flat[:, self.dims_to_use], axis=0, keepdims=True)
        self.std = np.std(data_flat[:, self.dims_to_use], axis=0, keepdims=True)

        if plot_data:
            for i in self.dims_to_use:
                plt.title("Dimension: " + str(i))
                plt.hist(data_flat[:, i])
                plt.show()

        data_out = [x for x in data_in_n]
        for idx in range(len(data_out)):
            data_out[idx][:, self.dims_to_use] -= self.mean
            data_out[idx][:, self.dims_to_use] = data_out[idx][:, self.dims_to_use]/self.std

        data_out = [(data_in[idx][0], data_in[idx][1], data_out[idx], data_in[idx][3], data_in[idx][4])
                    for idx in range(len(data_in))]

        return data_out






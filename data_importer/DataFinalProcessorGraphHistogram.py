import numpy as np
import matplotlib.pyplot as plt


class DataFinalProcessorGraphHistogram:
    """
    Plots histogram of graph sizes that are added as input. Does nothing to the data.
    """

    def __call__(self, data_in):
        """
        Plots histogram of graph sizes that are added as input. Does nothing to the data.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        graph_sizes = [x[1].shape[0] for x in data_in]

        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300

        plt.title("DataFinalProcessorGraphHistogram: Graph #Nodes Histogram")
        plt.hist(graph_sizes, bins=list(range(0, 300, 10)))
        plt.show()

        return data_in






import networkx as nx
import matplotlib.pyplot as plt


class DataRawPreProcessorGraphSizeHistogram:
    """
    Plots histogram of graph sizes that are added as input. Does nothing to the data.
    """

    def __call__(self, data_in):
        """
        Plots histogram of graph sizes that are added as input. Does nothing to the data.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """
        graph_sizes = [x[1].number_of_nodes() for x in data_in]

        plt.figure(dpi=500)
        plt.title("Network Size Histogram")
        plt.xlabel('Number of nodes in Network')
        plt.ylabel("Counts")
        plt.hist(graph_sizes, bins=list(range(0, 100, 5)))
        plt.show()

        return data_in




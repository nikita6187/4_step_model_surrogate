import numpy as np
from data_importer.DataFinalProcessorBase import DataFinalProcessorBase
import progressbar


class DataFinalProcessorRemoveTooLargeGraphs(DataFinalProcessorBase):

    def __init__(self, max_graph_size):
        self.max_graph_size = max_graph_size

    def __call__(self, data_in):
        """
        Removes graphs which are large than the set value.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        # find graphs too large
        adj_size = [x[1].shape[0] <= self.max_graph_size for x in data_in]

        # remove them
        data_out = []

        for index in progressbar.progressbar(range(len(adj_size))):
            if adj_size[index]:
                data_out.append(data_in[index])

        # print amount removed
        print("% Removed: " + str((len(data_in) - len(data_out))/len(data_in) * 100))

        # return
        return data_out


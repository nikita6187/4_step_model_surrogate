import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorNormalizeAttribute:
    """
    Normalizes specified attributes to be between 0 and 1.
    """

    def __init__(self, attributes_to_normalize):
        """
        :param attributes_to_normalize: List of names of attributes to normalize
        """
        self.attributes_to_normalize = attributes_to_normalize
        self.dic_used = None

    def __call__(self, data_in):
        """
         Normalizes specified attributes to be between 0 and 1.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        print("DataRawPreProcessorNormalizeAttribute: Normalizing attributes - 2 parts")

        dic = {}

        for attribute in self.attributes_to_normalize:
            dic[attribute] = {}

        # First get min and max
        for index, graph in progressbar.progressbar(data_in):

            for attribute in self.attributes_to_normalize:
                dic[attribute][index] = {}
                dic[attribute][index]["min"] = np.inf
                dic[attribute][index]["max"] = -np.inf

            for node in graph.nodes:
                for attribute in self.attributes_to_normalize:
                    if graph.nodes[node][attribute] > dic[attribute][index]["max"]:
                        dic[attribute][index]["max"] = graph.nodes[node][attribute]

                    if graph.nodes[node][attribute] < dic[attribute][index]["min"]:
                        dic[attribute][index]["min"] = graph.nodes[node][attribute]

        # Next normalize
        for index, graph in progressbar.progressbar(data_in):
            for node in graph.nodes:
                for attribute in self.attributes_to_normalize:
                    graph.nodes[node][attribute] = (graph.nodes[node][attribute] - dic[attribute][index]["min"]) / (
                                dic[attribute][index]["max"] - dic[attribute][index]["min"])

        self.dic_used = dic

        return data_in





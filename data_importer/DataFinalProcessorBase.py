import numpy as np


class DataFinalProcessorBase:
    """
    - Base class
    - Takes numpy List of networks as input and outputs numpy List of networks
    - Does e.g. normalization
    - Can also be stacked arbitrarily
    """

    def process_data(self, data_in):
        """
        Processes data.
        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        raise NotImplementedError("DataRawPreProcessorBase: Not implemented")






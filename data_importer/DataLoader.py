import networkx as nx
import pickle


class DataLoader:
    """
    Done at every training (optionally cached).
    Takes as input the path to the pickle object produced by the Data Converter, and produces list of (index, networkx)
    graphs.
    """

    def __init__(self, path_to_pickle_dataset):
        self.path_to_pickle_dataset = path_to_pickle_dataset

    def __call__(self):

        print("Loading data")

        with open(self.path_to_pickle_dataset, 'rb') as handle:
            data = pickle.load(handle)

        return data








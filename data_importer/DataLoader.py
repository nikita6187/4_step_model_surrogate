import networkx as nx
import pickle


class DataLoader:
    """
    Done at every training (optionally cached).
    Takes as input the path to the pickle object produced by the Data Converter, and produces list of (index, networkx)
    graphs. Can be a list of datasets, then will concatenate and use multi-indices.
    """

    def __init__(self, path_to_pickle_dataset):
        self.path_to_pickle_dataset = path_to_pickle_dataset

    def __call__(self):

        print("Loading data")

        if isinstance(self.path_to_pickle_dataset, list):
            data = []
            # Load in all in list
            for dataset_index in range(len(self.path_to_pickle_dataset)):

                with open(self.path_to_pickle_dataset[dataset_index], 'rb') as handle:
                    temp_data = pickle.load(handle)

                # modify indices to be hierarchical
                temp_data = [((dataset_index, ind), G) for ind, G in temp_data]

                # extend original
                data.extend(temp_data)

        else:
            with open(self.path_to_pickle_dataset, 'rb') as handle:
                data = pickle.load(handle)

        return data








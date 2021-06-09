import networkx as nx
import pickle


class DataLoader:
    """
    Done at every training (optionally cached).
    Takes as input the path to the pickle object produced by the Data Converter, and produces list of networkx graphs.
    """

    def __init__(self, path_to_pickle_dataset):
        self.path_to_pickle_dataset = path_to_pickle_dataset

    def load_data(self):
        with open(self.path_to_pickle_dataset, 'rb') as handle:
            data = pickle.load(handle)

        return data


data_loader = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle")
dataset = data_loader.load_data()





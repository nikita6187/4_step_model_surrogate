from data_importer.DataRawPreProcessorBase import DataRawPreProcessorBase


class DataRawPreProcessorIdentity(DataRawPreProcessorBase):
    """
    Preprocessor that does nothing to data. Used for testing purposes.
    """

    def process_data(self, data_in):
        return data_in


# Example usage
from data_importer.DataLoader import DataLoader
from data_importer.DataNumpyConverter import DataNumpyConverter
data_loader = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle")
proc_identity = DataRawPreProcessorIdentity()
data_numpy_conv = DataNumpyConverter(["num_links"])

dataset = data_loader.load_data()
dataset = proc_identity.process_data(dataset)
dataset = data_numpy_conv.convert_networkx_to_numpy(dataset)


print("here")

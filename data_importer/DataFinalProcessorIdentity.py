from data_importer.DataFinalProcessorBase import DataFinalProcessorBase


class DataFinalProcessorIdentity(DataFinalProcessorBase):
    """
    Processor that does nothing to data. Used for testing purposes.
    """

    def __call__(self, data_in):
        return data_in


# Example usage
from data_importer.DataLoader import DataLoader
from data_importer.DataRawPreProcessorIdentity import DataRawPreProcessorIdentity
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataRawPreProcessorVisualize import DataRawPreProcessorVisualize
data_loader = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle")


dataset = data_loader()
dataset = DataRawPreProcessorIdentity()(dataset)
dataset = DataRawPreProcessorVisualize(id_to_visualize=1, node_attribute_to_visualize="employed_car",
                                   edge_attribute_to_visualize="link_prt_volume")(dataset)
dataset = DataNumpyConverter(["num_links"])(dataset)
dataset = DataFinalProcessorIdentity()(dataset)

print("Finished")


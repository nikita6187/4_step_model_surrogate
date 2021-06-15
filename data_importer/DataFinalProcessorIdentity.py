from data_importer.DataFinalProcessorBase import DataFinalProcessorBase



class DataFinalProcessorIdentity(DataFinalProcessorBase):
    """
    Processor that does nothing to data. Used for testing purposes.
    """

    def process_data(self, data_in):
        return data_in




# Example usage
from data_importer.DataLoader import DataLoader
from data_importer.DataRawPreProcessorIdentity import DataRawPreProcessorIdentity
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataRawPreProcessorVisualize import DataRawPreProcessorVisualize
data_loader = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle")
proc_identity = DataRawPreProcessorIdentity()
data_numpy_conv = DataNumpyConverter(["num_links"])
postproc_identity = DataFinalProcessorIdentity()
vis = DataRawPreProcessorVisualize(id_to_visualize=1, node_attribute_to_visualize="employed_car",
                                   edge_attribute_to_visualize="link_prt_volume")


dataset = data_loader.load_data()
dataset = proc_identity.process_data(dataset)
dataset = vis.process_data(dataset)
dataset = data_numpy_conv.convert_networkx_to_numpy(dataset)
dataset = postproc_identity.process_data(dataset)

print("Finished")


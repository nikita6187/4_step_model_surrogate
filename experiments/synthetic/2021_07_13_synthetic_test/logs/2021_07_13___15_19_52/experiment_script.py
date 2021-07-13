from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataFinalProcessorStandardizeInputs import DataFinalProcessorStandardizeInputs
from data_importer.DataLoader import DataLoader
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataRawPreProcessorBucket import DataRawPreProcessorBucket
from data_importer.DataRawPreProcessorCreateZoneNodes import DataRawPreProcessorCreateZoneNodes
from data_importer.DataRawPreProcessorIdentity import DataRawPreProcessorIdentity
from data_importer.DataRawPreProcessorLineGraph import DataRawPreProcessorLineGraph
from data_importer.DataRawPreProcessorNormalizeAttribute import DataRawPreProcessorNormalizeAttribute
from data_importer.DataRawPreProcessorRemoveAttributes import DataRawPreProcessorRemoveAttributes
from data_importer.DataRawPreProcessorVisualize import DataRawPreProcessorVisualize
from data_importer.DataSplitter import DataSplitter
from experiments.experiment_logger import ExperimentLogger
import os
import sys


# Set up logger
logger = ExperimentLogger(os.path.abspath(__file__))
sys.stdout = logger
sys.stderr = logger

# TODO: check what we're loading in for the dataset

def load_in_data():
    # Load in Data
    dataset = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\experiments\data\synthetic_10k\2021_07_13\2021_07_13_10k_synthetic.pickle")()
    dataset = DataRawPreProcessorIdentity()(dataset)
    #                                       edge_attribute_to_visualize="link_prt_volume")(dataset)
    dataset = DataRawPreProcessorRemoveAttributes(node_attributes_to_remove=["num_links", "pax_board", "pax_alight",
                                                                             "connected_nodes"],
                                                  edge_attributes_to_remove=["origin_node_id", "destination_node_id",
                                                                             "link_numlanes", "link_prt_vcur",
                                                                             'link_prt_t0', 'like_prt_tcur',
                                                                             'link_put_tcur_bus', 'link_put_tcur_walk',
                                                                             'headway'])(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes()(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorLineGraph()(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    #dataset, outputs = DataRawPreProcessorBucket({"link_prt_volume": [0, 10, 500, 10000], "link_put_volume": [0, 5, 10000]},
    #                                             delete_old_feature=True)(dataset)
    outputs = ["link_prt_volume"]
    raise Exception("test")
    #outputs = sorted(outputs)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(outputs)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=list(range(0, 14)))(dataset, plot_data=False)
    dataset = DataFinalProcessorNormalizeOutput(dim_to_normalize=0)(dataset)
    dataset_training, dataset_validation, dataset_test = DataSplitter(training_split=0.6, validation_split=0.2,
                                                                      test_split=0.2)(dataset)

    print("Finished Loading data in!")
    return dataset_training, dataset_validation, dataset_test


dataset_training, dataset_validation, dataset_test = load_in_data()





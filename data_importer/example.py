from data_importer.DataConverter import DataConverter
from data_importer.DataLoader import DataLoader
from data_importer.DataRawPreProcessorIdentity import DataRawPreProcessorIdentity
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataRawPreProcessorVisualize import DataRawPreProcessorVisualize
from data_importer.DataRawPreProcessorRemoveAttributes import DataRawPreProcessorRemoveAttributes
from data_importer.DataRawPreProcessorLineGraph import DataRawPreProcessorLineGraph
from data_importer.DataRawPreProcessorCreateZoneNodes import DataRawPreProcessorCreateZoneNodes
from data_importer.DataFinalProcessorStandardizeInputs import DataFinalProcessorStandardizeInputs
from data_importer.DataRawPreProcessorBucket import DataRawPreProcessorBucket
from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataRawPreProcessorNormalizeAttribute import DataRawPreProcessorNormalizeAttribute
data_loader = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle")
from data_importer.DataSplitter import DataSplitter


# THIS STEP ONLY HAS TO BE DONE ONCE!
paths_to_data = [r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_generation\synthetic\datasets\linear_node_15_80_10k\\2021_06_04___09_08_04\generated_json\\"]
path_to_save_pickle_object = r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle"
dc = DataConverter(paths_to_data, path_to_save_pickle_object)()


# THESE STEPS ARE RUN EVERY TIME!
dataset = data_loader()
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
#outputs = sorted(outputs)
dataset, input_feature_names, output_feature_name = DataNumpyConverter(outputs)(dataset)
dataset = DataFinalProcessorStandardizeInputs(dims_to_use=list(range(0, 14)))(dataset, plot_data=False)
dataset = DataFinalProcessorNormalizeOutput(dim_to_normalize=0)(dataset)
dataset_training, dataset_validation, dataset_test = DataSplitter(training_split=0.6, validation_split=0.2,
                                                                  test_split=0.2)(dataset)

print("Finished")

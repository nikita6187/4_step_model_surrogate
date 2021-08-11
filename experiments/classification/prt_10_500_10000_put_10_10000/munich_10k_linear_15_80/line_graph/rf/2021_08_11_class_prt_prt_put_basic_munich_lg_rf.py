import time
from data_importer.DataFinalProcessorFlattenAndPad import DataFinalProcessorFlattenAndPad
from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataFinalProcessorRemoveTooLarge import DataFinalProcessorRemoveTooLargeGraphs
from data_importer.DataFinalProcessorStandardizeInputs import DataFinalProcessorStandardizeInputs
from data_importer.DataLoader import DataLoader
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataPostProcessorPyTorchGeo import DataPostProcessorPyTorchGeo
from data_importer.DataRawPreProcessorBucket import DataRawPreProcessorBucket
from data_importer.DataRawPreProcessorBucketIDEdges import DataRawPreProcessorBucketIDEdges
from data_importer.DataRawPreProcessorCreateZoneNodes import DataRawPreProcessorCreateZoneNodes
from data_importer.DataRawPreProcessorIdentity import DataRawPreProcessorIdentity
from data_importer.DataRawPreProcessorLineGraph import DataRawPreProcessorLineGraph
from data_importer.DataRawPreProcessorNormalizeAttribute import DataRawPreProcessorNormalizeAttribute
from data_importer.DataRawPreProcessorRemoveAttributes import DataRawPreProcessorRemoveAttributes
from data_importer.DataRawPreProcessorVisualize import DataRawPreProcessorVisualize
from data_importer.DataSplitter import DataSplitter
from data_importer.DataRawPreProcessorBucketID import DataRawPreProcessorBucketID
from data_importer.DataFinalProcessorGraphHistogram import DataFinalProcessorGraphHistogram
from data_importer.DataRawPreProcessorGraphSizeHistogram import DataRawPreProcessorGraphSizeHistogram
from experiments.dataset_cache.cache_manager import CacheManager
from experiments.experiment_logger import ExperimentLogger
import os
import sys
from data_importer.DataHelper import DataHelper
import numpy as np
import copy

from experiments.grid_search_runner import GridSearchRunner


# Set up logger and grid search runner
logger = ExperimentLogger(os.path.abspath(__file__), grid_search=False)
sys.stdout = logger
sys.stderr = logger


# DATA FORMAT:
# Node attrs to use as input: x_coord, y_coord, is_zone, employed_car, employed_no_car, workplaces,
#                             shopping, others, is_stop
# Edge attrs to use as input: bus_line, link_type, link_length, link_prt_capacity, link_prt_v0, forward
# Output: edge atts 'link_prt_volume', 'link_put_volume'

def load_in_data(indices_check=None):
    """
    :param indices_check: Tuple of three lists [train_indices, valid_indices, test_indices]. If none, then generates
    them. Should only be done once, as cache manager then makes sure that indices stay the same.
    :return: dataset and meta info
    """

    default_edge_fill_in_data = {
        "bus_line": True,
        "link_type": 1.0,
        "link_length": 0.0,
        "link_prt_capacity": 10000,
        "link_prt_v0": 50.0,
        "link_prt_volume": 0.0,  # TODO:   maybe make this the sum of incoming volumes
        "link_put_volume": 0.0,  # TODO:   maybe make this the sum of incoming volumes
        "forward": 0.0,  # TODO: make this smarter
    }

    # Load in Data
    dataset = DataLoader(path_to_pickle_dataset=r"/media/nikita/Large/Dropbox/Dropbox/Documents/Transportation Systems Engineering/Thesis/repo/4_step_model_surrogate/experiments/data/munich_10k_linear_15_80/2021_07_28/2021_07_28_10k_munich.pickle")()
    dataset = DataRawPreProcessorGraphSizeHistogram()(dataset)
    dataset = DataRawPreProcessorRemoveAttributes(node_attributes_to_remove=["num_links", "pax_board", "pax_alight",
                                                                             "connected_nodes"],
                                                  edge_attributes_to_remove=["origin_node_id", "destination_node_id",
                                                                             "link_numlanes", "link_prt_vcur",
                                                                             'link_prt_t0', 'like_prt_tcur',
                                                                             'link_put_tcur_bus', 'link_put_tcur_walk',
                                                                             'headway',
                                                                             'link_put_volume_without_walk'])(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset = DataRawPreProcessorBucketIDEdges({"link_prt_volume": [10, 500, 1000000],
                                                "link_put_volume": [10, 100000]})(dataset)
    dataset_pre_linegraph = copy.deepcopy(dataset)
    dataset = DataRawPreProcessorLineGraph(coord_offset=(0.01, 0.01))(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(output_attributes=["link_prt_volume",
                                                                                              "link_put_volume"])\
        (dataset, raw_dataset_as_extra=dataset_pre_linegraph)

    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=200)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 6, 7, 8, 10, 11, 12])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorFlattenAndPad()(dataset)
    dataset_training, dataset_validation, dataset_test, valid_indices = DataSplitter(
        training_split=0.6, validation_split=0.2, test_split=0.2, debug_output=False)(dataset, indices_check)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    dataset_training = data_helper.merge_adj_and_input(dataset_training)
    training_input, training_target, training_target_mask = data_helper.split_inp_out(dataset_training)
    dataset_validation = data_helper.merge_adj_and_input(dataset_validation)
    validation_input, validation_target, validation_target_mask = data_helper.split_inp_out(dataset_validation)

    print("Finished loading in dataset")

    return training_input, training_target, training_target_mask, validation_input, validation_target, \
       validation_target_mask, input_feature_names, output_feature_name, valid_indices


cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
training_input, training_target, training_target_mask, validation_input, validation_target, \
       validation_target_mask, input_feature_names, output_feature_name, valid_indices = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)


print("Final preparations")

training_input_np = np.asarray(training_input)
training_target_np = np.asarray(training_target)
training_target_mask_np = np.asarray(training_target_mask)

validation_input_np = np.asarray(validation_input)
validation_target_np = np.asarray(validation_target)
validation_target_mask_np = np.asarray(validation_target_mask)


# ML model here
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report


regr = MultiOutputClassifier(RandomForestClassifier(max_depth=50, max_samples=2000, n_estimators=50,
                                                    random_state=0, verbose=0, n_jobs=-1))

# regr = RandomForestClassifier(max_depth=50, max_samples=2000, n_estimators=50, random_state=0, verbose=0, n_jobs=-1)
regr.fit(training_input_np, training_target_np)

print("Finished RF training")

#print("Training Acc: " + str(regr.score(np.asarray(training_input), np.asarray(training_target))))
#print("Validation Acc: " + str(regr.score(np.asarray(validation_input), np.asarray(validation_target))))


pred = regr.predict(validation_input_np)
training_pred = regr.predict(training_input_np)


print("Overall Training Acc: " + str(accuracy_score(training_target_np.flatten(), training_pred.flatten(),
                                                    sample_weight=training_target_mask_np.flatten())))

print("Overall Validation Acc: " + str(accuracy_score(validation_target_np.flatten(), pred.flatten(),
                                                      sample_weight=validation_target_mask_np.flatten())))

print("Validation scores:")
print(classification_report(validation_target_np.flatten(), pred.flatten(),
                            sample_weight=validation_target_mask_np.flatten()))

print("Training scores:")
print(classification_report(training_target_np.flatten(), training_pred.flatten(),
                            sample_weight=training_target_mask_np.flatten()))


print("Finished RF experiment")

print("Starting majority class experiment")

most_common_class = np.argmax(np.bincount(training_target_np.flatten()))
majority_training_pred = np.ones(training_target_np.shape) * most_common_class
majority_val_pred = np.ones(validation_target_np.shape) * most_common_class


print("Majority Validation scores:")
print(classification_report(validation_target_np.flatten(), majority_val_pred.flatten(),
                            sample_weight=validation_target_mask_np.flatten()))

print("Majority Training scores:")
print(classification_report(training_target_np.flatten(), majority_training_pred.flatten(),
                            sample_weight=training_target_mask_np.flatten()))

print("Finished majority class experiment")

# Save model
logger.save_model_pickle(regr)










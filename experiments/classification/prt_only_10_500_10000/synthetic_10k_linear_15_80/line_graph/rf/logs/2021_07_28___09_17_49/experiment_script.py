from data_importer.DataFinalProcessorFlattenAndPad import DataFinalProcessorFlattenAndPad
from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataFinalProcessorRemoveTooLarge import DataFinalProcessorRemoveTooLargeGraphs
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
from data_importer.DataRawPreProcessorBucketID import DataRawPreProcessorBucketID
from data_importer.DataFinalProcessorGraphHistogram import DataFinalProcessorGraphHistogram
from experiments.experiment_logger import ExperimentLogger
import os
import sys
from data_importer.DataHelper import DataHelper
import numpy as np


# Set up logger
logger = ExperimentLogger(os.path.abspath(__file__))
sys.stdout = logger
sys.stderr = logger


# DATA FORMAT:
# Node attrs to use as input: x_coord, y_coord, is_zone, employed_car, employed_no_car, workplaces,
#                             shopping, others, is_stop
# Edge attrs to use as input: bus_line, link_type, link_length, link_prt_capacity, link_prt_v0,
# Output: edge att 'link_prt_volume'

def load_in_data():

    default_edge_fill_in_data = {
        "bus_line": True,
        "link_type": 1.0,
        "link_length": 0.0,
        "link_prt_capacity": 10000,
        "link_prt_v0": 50.0,
        "link_prt_volume": 0.0,  # TODO: maybe make this the sum of incoming volumes
    }

    # Load in Data
    dataset = DataLoader(path_to_pickle_dataset=r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\experiments\data\synthetic_10k\2021_07_13\2021_07_13_10k_synthetic.pickle")()
    dataset = DataRawPreProcessorIdentity()(dataset)
    #                                       edge_attribute_to_visualize="link_prt_volume")(dataset)
    dataset = DataRawPreProcessorRemoveAttributes(node_attributes_to_remove=["num_links", "pax_board", "pax_alight",
                                                                             "connected_nodes"],
                                                  edge_attributes_to_remove=["origin_node_id", "destination_node_id",
                                                                             "link_numlanes", "link_prt_vcur",
                                                                             'link_prt_t0', 'like_prt_tcur',
                                                                             'link_put_volume',
                                                                             'link_put_tcur_bus', 'link_put_tcur_walk',
                                                                             'headway',
                                                                             'link_put_volume_without_walk'])(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorLineGraph()(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="is_zone")(dataset)
    dataset = DataRawPreProcessorBucketID(
        {"link_prt_volume": [10, 500, 1000000]})(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=2, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter("link_prt_volume")(dataset)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=100000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 5, 6, 7, 9, 10, 11])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorFlattenAndPad()(dataset)
    dataset_training, dataset_validation, dataset_test = DataSplitter(training_split=0.6, validation_split=0.2,
                                                                      test_split=0.2, debug_output=False)(dataset)
    print("Finished Loading data in!")
    return dataset_training, dataset_validation, dataset_test


dataset_training, dataset_validation, dataset_test = load_in_data()
# Each dataset of format (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)

# Final data processing
data_helper = DataHelper()
dataset_training = data_helper.merge_adj_and_input(dataset_training)
training_input, training_target, training_target_mask = data_helper.split_inp_out(dataset_training)
dataset_validation = data_helper.merge_adj_and_input(dataset_validation)
validation_input, validation_target, validation_target_mask = data_helper.split_inp_out(dataset_validation)


training_input_np = np.asarray(training_input)
training_target_np = np.asarray(training_target)
training_target_mask_np = np.asarray(training_target_mask)

validation_input_np = np.asarray(validation_input)
validation_target_np = np.asarray(validation_target)
validation_target_mask_np = np.asarray(validation_target_mask)

print("Finished loading in dataset")


# ML model here
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

regr = MultiOutputClassifier(RandomForestClassifier(max_depth=50, max_samples=2000, n_estimators=50,
                                                    random_state=0, verbose=0, n_jobs=-1))
# regr = RandomForestClassifier(random_state=0, verbose=0, n_jobs=-1)
regr.fit(training_input, training_target)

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






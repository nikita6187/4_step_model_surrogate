import time

from sklearn.neural_network import MLPClassifier, MLPRegressor

from data_importer.DataFinalProcessorFlattenAndPad import DataFinalProcessorFlattenAndPad
from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataFinalProcessorRemoveTooLarge import DataFinalProcessorRemoveTooLargeGraphs
from data_importer.DataFinalProcessorScaleOutputManually import DataFinalProcessorScaleOutputManually
from data_importer.DataFinalProcessorStandardizeInputs import DataFinalProcessorStandardizeInputs
from data_importer.DataLoader import DataLoader
from data_importer.DataNumpyConverter import DataNumpyConverter
from data_importer.DataPostProcessorPyTorchGeo import DataPostProcessorPyTorchGeo
from data_importer.DataRawPreProcessorAddEdgeDirection import DataRawPreProcessorAddEdgeDirection
from data_importer.DataRawPreProcessorBucket import DataRawPreProcessorBucket
from data_importer.DataRawPreProcessorBucketIDEdges import DataRawPreProcessorBucketIDEdges
from data_importer.DataRawPreProcessorCreateZoneNodes import DataRawPreProcessorCreateZoneNodes
from data_importer.DataRawPreProcessorDirectGraph import DataRawPreProcessorDirectGraph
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


# Data hyperparams - NOTE: if change, then refresh cache!!!
output_scaling_prt = 250.0
output_scaling_put = 250.0


# DATA FORMAT:
# Node attrs to use as input: x_coord, y_coord, is_zone, employed_car, employed_no_car, workplaces,
#                             shopping, others, is_stop
# Edge attrs to use as input: bus_line, link_type, link_length, link_prt_capacity, link_prt_v0, forward, x_dir, y_dir
# Output: edge att 'link_prt_volume'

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
        "link_put_volume_without_walk": 0.0,  # TODO:      maybe make this the sum of incoming volumes
        "forward": 0.0,  # TODO: make this smarter
    }

    for_node_attributes = {
        "bus_line": False,
        "link_type": -1.0,
        "link_length": 0,
        "link_prt_capacity": 0,
        "link_put_volume_without_walk": 0.0,
        "link_prt_volume": 0.0,
        "link_prt_v0": 0,
        "forward": -1.0,
        "x_dir": 0.0,
        "y_dir": 0.0,
        "is_node": 1.0,
    }

    for_edge_attributes = {
        "x_coord": 0.0,
        "y_coord": 0.0,
        "is_zone": False,
        "employed_car": 0.0,
        "employed_no_car": 0.0,
        "workplaces": 0.0,
        "shopping": 0.0,
        "others": 0.0,
        "is_stop": 0.0,
        "is_node": 0.0,
    }

    # Load in Data
    dataset = DataLoader(
        path_to_pickle_dataset=r"/home/nikita/TSE/4_step_model_surrogate/experiments/data/munich_10k_linear_15_80/2021_07_28/2021_07_28_10k_munich.pickle")()

    dataset = DataRawPreProcessorGraphSizeHistogram()(dataset)
    dataset = DataRawPreProcessorRemoveAttributes(node_attributes_to_remove=["num_links", "pax_board", "pax_alight",
                                                                             "connected_nodes"],
                                                  edge_attributes_to_remove=["origin_node_id", "destination_node_id",
                                                                             "link_numlanes", "link_prt_vcur",
                                                                             'link_prt_t0', 'like_prt_tcur',
                                                                             'link_put_tcur_bus', 'link_put_tcur_walk',
                                                                             'headway',
                                                                             'link_put_volume'])(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset_pre_directgraph = copy.deepcopy(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset = DataRawPreProcessorAddEdgeDirection()(dataset)
    dataset = DataRawPreProcessorDirectGraph(default_node_attributes=for_node_attributes,
                                             default_edge_attributes=for_edge_attributes)(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(
        output_attributes=["link_prt_volume", "link_put_volume_without_walk"])(dataset,
                                                                               raw_dataset_as_extra=dataset_pre_directgraph)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=10000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 7, 8, 9, 11, 12, 13])(dataset, plot_data=False)
    dataset = DataFinalProcessorScaleOutputManually(dim_to_scale=0, scaling_factor=1.0 / output_scaling_prt, log=False)(
        dataset)  # PrT scale
    dataset = DataFinalProcessorScaleOutputManually(dim_to_scale=1, scaling_factor=1.0 / output_scaling_put, log=False)(
        dataset)  # PuT scale
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset_training, dataset_validation, dataset_test, valid_indices = DataSplitter(
        training_split=0.6, validation_split=0.2, test_split=0.2, debug_output=False)(dataset, indices_check)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    training_input, training_target = data_helper.split_nodes_orginal_edges(dataset_training)
    validation_input, validation_target = data_helper.split_nodes_orginal_edges(dataset_validation)
    test_input, test_target = data_helper.split_nodes_orginal_edges(dataset_test)

    print("Finished loading in dataset")

    return training_input, training_target, validation_input, validation_target, input_feature_names, \
        output_feature_name, valid_indices, test_input, test_target


cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
training_input, training_target, validation_input, validation_target, input_feature_names, \
       output_feature_name, valid_indices, test_input, test_target = cache_manager(load_in_data)


print("Final preparations")

training_input_np = np.asarray(training_input)
training_target_np_full = np.asarray(training_target)

validation_input_np = np.asarray(validation_input)
validation_target_np_full = np.asarray(validation_target)

test_input_np = np.asarray(test_input)
test_target_np_full = np.asarray(test_target)

print("Starting RF experiments")

# ML model here
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.metrics import classification_report, f1_score

mask_below_val = 10.0
mask_below_val_processed = mask_below_val/output_scaling_prt


def scale_appr(y_masked, pred_masked, log_preprocess=False):

    output_scaling = output_scaling_prt

    if log_preprocess:
        pred_masked = np.exp(pred_masked) - 1.0
        y_masked = np.exp(y_masked) - 1.0

    pred_masked = pred_masked * output_scaling
    y_masked = y_masked * output_scaling

    # Mask low values out
    y_low_mask = y_masked >= mask_below_val
    y_masked = y_masked[y_low_mask]
    pred_masked = pred_masked[y_low_mask]

    return y_masked, pred_masked


def training_run(targets_tr, targets_val, targets_test):

    # Note: multioutput classifier crashes on the dataset

    regr = RandomForestRegressor(max_depth=50, max_samples=2000, n_estimators=50, random_state=0, verbose=0, n_jobs=-1)
    regr.fit(training_input_np, targets_tr)

    print("Finished RF training")

    print("=========== RF VALIDATION ========================================")
    rf_valid_pred = regr.predict(validation_input_np)
    rf_valid_targets, rf_valid_pred = scale_appr(targets_val, rf_valid_pred)
    rf_valid_f1 = mean_absolute_error(rf_valid_targets, rf_valid_pred)
    rf_valid_r2 = r2_score(rf_valid_targets, rf_valid_pred)

    print("True outputs")
    ExperimentLogger.print_histogram(rf_valid_targets)
    print("Predicted outputs")
    ExperimentLogger.print_histogram(rf_valid_pred)
    print("MAE: " + str(rf_valid_f1))
    print("R^2: " + str(rf_valid_r2))

    print("=========== RF TEST ========================================")
    rf_test_pred = regr.predict(test_input_np)
    rf_test_targets, rf_test_pred = scale_appr(targets_test, rf_test_pred)
    rf_test_f1 = mean_absolute_error(rf_test_targets, rf_test_pred)
    rf_test_r2 = r2_score(rf_test_targets, rf_test_pred)

    print("True outputs")
    ExperimentLogger.print_histogram(rf_test_targets)
    print("Predicted outputs")
    ExperimentLogger.print_histogram(rf_test_pred)
    print("MAE: " + str(rf_test_f1))
    print("R^2: " + str(rf_test_r2))

    print("Finished RF experiment")

    print("Starting MLP experiments")
    mlp_regr = MLPRegressor(verbose=True, random_state=0, n_iter_no_change=3, hidden_layer_sizes=(100, 100, 100))
    mlp_regr.fit(training_input_np, targets_tr)

    print("=========== MLP VALIDATION ========================================")
    mlp_valid_pred = mlp_regr.predict(validation_input_np)
    mlp_valid_targets, mlp_valid_pred = scale_appr(targets_val, mlp_valid_pred)
    mlp_valid_f1 = mean_absolute_error(mlp_valid_targets, mlp_valid_pred)
    mlp_valid_r2 = r2_score(mlp_valid_targets, mlp_valid_pred)

    print("True outputs")
    ExperimentLogger.print_histogram(mlp_valid_targets)
    print("Predicted outputs")
    ExperimentLogger.print_histogram(mlp_valid_pred)
    print("MAE: " + str(mlp_valid_f1))
    print("R^2: " + str(mlp_valid_r2))

    print("=========== MLP TEST ========================================")
    mlp_test_pred = mlp_regr.predict(test_input_np)
    mlp_test_targets, mlp_test_pred = scale_appr(targets_test, mlp_test_pred)
    mlp_test_f1 = mean_absolute_error(mlp_test_targets, mlp_test_pred)
    mlp_test_r2 = r2_score(mlp_test_targets, mlp_test_pred)

    print("Test scores:")
    ExperimentLogger.print_histogram(mlp_test_pred)
    print("MLP MAE: " + str(mlp_test_f1))
    print("R^2: " + str(mlp_test_r2))

    print("Finished MLP experiments")

    print("Starting 0-Model class experiment")

    most_common_class = np.mean(targets_tr[targets_tr > mask_below_val_processed])

    print("=========== MAJORITY VALIDATION ========================================")
    majority_valid_pred = np.ones(targets_val.shape) * most_common_class
    majority_valid_targets, majority_valid_pred = scale_appr(targets_val, majority_valid_pred)
    majority_valid_f1 = mean_absolute_error(majority_valid_targets, majority_valid_pred)
    majority_valid_r2 = r2_score(majority_valid_targets, majority_valid_pred)

    ExperimentLogger.print_histogram(majority_valid_pred)
    print("0-Model Validation scores:" + str(majority_valid_f1))
    print("R^2 Validation: " + str(majority_valid_r2))

    print("=========== MAJORITY TEST ========================================")
    majority_test_pred = np.ones(targets_test.shape) * most_common_class
    majority_test_targets, majority_test_pred = scale_appr(targets_test, majority_test_pred)
    majority_test_f1 = mean_absolute_error(majority_test_targets, majority_test_pred)
    majority_test_r2 = r2_score(majority_test_targets, majority_test_pred)

    ExperimentLogger.print_histogram(majority_test_pred)
    print("0-Model Test scores:" + str(majority_test_f1))
    print("R^2: " + str(majority_test_r2))

    print("Finished 0-Model class experiment")

    print("====================== DATASET STATISTICS ==========================")
    training_targets_scaled, _ = scale_appr(targets_tr, np.ones(targets_tr.shape) * most_common_class)
    print("Mean of training: " + str(np.mean(training_targets_scaled)))
    print("Mean of validation: " + str(np.mean(rf_valid_targets)))
    print("Mean of test: " + str(np.mean(majority_test_targets)))

    return rf_test_f1, majority_test_f1, mlp_test_f1


print("==================== PrT =============================")
prt_rf_f1, prt_majority_f1, prt_mlp_f1 = training_run(training_target_np_full[:, 0], validation_target_np_full[:, 0],
                                                      test_target_np_full[:, 0])


print("Final RF F1: " + str(prt_rf_f1))

print("Final 0-Model F1: " + str(prt_majority_f1))

print("Final MLP F1: " + str(prt_mlp_f1))




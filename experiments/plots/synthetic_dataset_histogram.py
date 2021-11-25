import math
import time
import traceback

from data_importer.DataFinalProcessorFlattenAndPad import DataFinalProcessorFlattenAndPad
from data_importer.DataFinalProcessorNormalizeOutput import DataFinalProcessorNormalizeOutput
from data_importer.DataFinalProcessorRemoveTooLarge import DataFinalProcessorRemoveTooLargeGraphs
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
import torch
import copy

from experiments.grid_search_runner import GridSearchRunner

torch.manual_seed(1337)


# Set up logger and grid search runner
logger = ExperimentLogger(os.path.abspath(__file__), grid_search=True)
sys.stdout = logger
sys.stderr = logger


grid_search_params = {
    "num_res_feed_forward_layers": [3],
    "link_prt_volume_buckets": [list(range(50, 4500, 50)),
                                list(range(25, 4500, 25)),
                                list(range(20, 4500, 10))],
}
grid_search_runner = GridSearchRunner(grid_search_params, logger=logger, verbose=True)


for idx in range(grid_search_runner.num_permutations):
    index, parameters = grid_search_runner.get_next_permutation()

    print("===================================== NEW RUN ==================================")
    print("With parameters: ")
    print(parameters)
    print("Excluding all values where targets are in [0, 10] veh/h")

    # DATA FORMAT:
    # Node attrs to use as input: x_coord, y_coord, is_zone, employed_car, employed_no_car, workplaces,
    #                             shopping, others, is_stop
    # Edge attrs to use as input: bus_line, link_type, link_length, link_prt_capacity, link_prt_v0, forward, x_dir,
    # y_dir
    # Output: edge att 'link_prt_volume'

    # We ignore the first bucket [0, 10] veh/h as we already have a very good predictor for it, and otherwise
    # it biases the data too much

    def load_in_data(indices_check=None):
        """
        :param indices_check: Tuple of three lists [train_indices, valid_indices, test_indices]. If none, then generates
        them. Should only be done once, as cache manager then makes sure that indices stay the same.
        :return: dataset and meta info
        """
        min_pred_val = 10.0
        bucket_to_ignore = 0  # Ignore bucket [0, 10] veh/h

        link_prt_volume_buckets = parameters["link_prt_volume_buckets"]

        # Process multi dataset valid indices
        assert indices_check is not None, "Loading data: need external indices from Munich dataset!"
        indices_check = [indices_check[0], indices_check[1], indices_check[2]]
        indices_check[0] = None
        dataset_index_for_validation = 0
        indices_check[1] = [(dataset_index_for_validation, x) for x in indices_check[1]]
        indices_check[2] = [(dataset_index_for_validation, x) for x in indices_check[2]]

        # Insert min_pred_val to be bucket, and then ignore during training
        link_prt_volume_buckets.insert(0, min_pred_val)

        link_put_volume_buckets = [10, 300, 1000000]  # Not used right now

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

        # Load in Data, order is important for indexing
        dataset_paths = [r"/home/nikita/TSE/4_step_model_surrogate/experiments/data/synthetic_10k/2021_07_29/2021_07_29_10k_synthetic.pickle"]

        dataset = DataLoader(path_to_pickle_dataset=dataset_paths)()
        dataset = DataRawPreProcessorGraphSizeHistogram()(dataset)


    cache_manager = CacheManager(
        dataset_name=CacheManager.get_dataset_name_combined_munich_synthetic_10k_linear_15_80(),
        dataset_cache_folder_path="linux")
    cache_manager(load_in_data, force_fresh_load=True)  # We have to load in fresh, due to buckets



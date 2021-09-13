import bz2
import math
import pickle
import time
import traceback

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
import torch
import copy

from experiments.grid_search_runner import GridSearchRunner

torch.manual_seed(1337)

# Set up logger and grid search runner
logger = ExperimentLogger(os.path.abspath(__file__), grid_search=True)
sys.stdout = logger
sys.stderr = logger

grid_search_params = {
    "num_layers": [70],
    "hidden_channels": [512],
}
grid_search_runner = GridSearchRunner(grid_search_params, logger=logger, verbose=True)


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

    output_scaling_prt = 250.0
    output_scaling_put = 250.0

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
    dataset_training, dataset_training_extras = data_helper.convert_to_pytorch_geo_node_mask(dataset_training,
                                                                                             classification=False)
    dataset_validation, dataset_validation_extras = data_helper.convert_to_pytorch_geo_node_mask(dataset_validation,
                                                                                                 classification=False)
    dataset_test, dataset_test_extras = data_helper.convert_to_pytorch_geo_node_mask(dataset_test, classification=False)

    print("Finished loading in dataset")

    return dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, \
           input_feature_names, output_feature_name, valid_indices, output_scaling_prt, output_scaling_put, \
           dataset_test, dataset_test_extras


cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, input_feature_names, \
    output_feature_name, valid_indices, output_scaling_prt, output_scaling_put, dataset_test, dataset_test_extras = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)


# We want to predict only where target values >10 veh/h
min_pred_val = 10.0
min_pred_val_processed = torch.log(torch.tensor((min_pred_val/output_scaling_prt) + 1))


# GCN model here

# First hyperparams
batch_size = 32

# Next data loading
import torch.nn
import torch_geometric
from torch_geometric.data import DataLoader
from torch_geometric.nn import GCN2Conv, GraphNorm
import torch.nn.functional as F
import torch.optim
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score

training_loader = DataLoader(dataset_training, batch_size=batch_size, shuffle=True)
validation_loader = DataLoader(dataset_validation, batch_size=1, shuffle=False)
test_loader = DataLoader(dataset_test, batch_size=1, shuffle=False)

num_input_features = dataset_training[0].num_node_features
num_output_features_prt = 1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN(torch.nn.Module):

    def __init__(self, hidden_channels, num_layers, alpha, theta, num_feed_forward, dropout=0.25):
        super(GCN, self).__init__()

        self.lin1 = torch.nn.Linear(num_input_features, hidden_channels)

        self.convs = torch.nn.ModuleList()

        for layer in range(num_layers):
            self.convs.extend([
                GraphNorm(hidden_channels),
                GCN2Conv(hidden_channels, alpha=alpha, theta=theta, layer=layer + 1, shared_weights=True,
                         normalize=True)]
            )

        self.linears = torch.nn.ModuleList()
        for layer in range(num_feed_forward):
            self.linears.extend([
                torch.nn.Linear(hidden_channels, hidden_channels),
                torch.nn.Linear(hidden_channels, hidden_channels)
            ]
            )

        self.dropout = dropout
        self.alpha = alpha
        self.lin_prt_final = torch.nn.Linear(hidden_channels, num_output_features_prt)

    def forward(self, data):

        x_0, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = x_1 = self.lin1(x_0)

        for idx in range(0, len(self.convs), 2):

            norm = self.convs[idx]
            conv = self.convs[idx + 1]

            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, x_1, edge_index, edge_weight)
            x = norm(x, batch=data.batch)
            x = x.relu()

        # Do final residual feed forward
        for idx in range(0, len(self.linears), 2):

            prev_x = x
            x = self.linears[idx](x)
            x = x.relu()

            x = self.linears[idx + 1](x)
            x = (1 - self.alpha) * x + (self.alpha * prev_x)

            x = x.relu()

        prt_x = self.lin_prt_final(x)
        # Don't do any non-linear transformations due to regression problem setting

        return prt_x


# load in model
with bz2.BZ2File("./logs/2021_09_08___11_48_36/model_0_running_backup.pbz2", 'rb') as handle:
    gcn = pickle.load(handle)

rec_mae = grid_search_runner.do_regr_mae_prt_validation_score_direct_graph(test_loader, model=gcn,
                                                                           device=device, verbose=True,
                                                                           dataset_validation_extras=dataset_test_extras,
                                                                           logger=logger,
                                                                           visualizations=False,
                                                                           output_scaling=output_scaling_prt,
                                                                           log_preprocess=False,
                                                                           mask_below_val=min_pred_val,
                                                                           plot_scatter_pred=True)




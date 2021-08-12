import math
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
import torch
import copy

from experiments.grid_search_runner import GridSearchRunner

torch.manual_seed(1337)


# Set up logger and grid search runner
logger = ExperimentLogger(os.path.abspath(__file__), grid_search=True)
sys.stdout = logger
sys.stderr = logger


grid_search_params = {
    "num_layers": [2, 5, 10],
    "hidden_channels": [256, 64],
    "norm": ["graph_norm", "dropout"]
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
                                                                             'link_put_volume_without_walk'])(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset = DataRawPreProcessorBucketIDEdges({"link_prt_volume": [10, 500, 1000000],
                                                "link_put_volume": [10, 300, 1000000]})(dataset)
    dataset_pre_linegraph = copy.deepcopy(dataset)
    dataset = DataRawPreProcessorLineGraph(coord_offset=(0.01, 0.01))(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(
        output_attributes=["link_prt_volume", "link_put_volume"])(dataset, raw_dataset_as_extra=dataset_pre_linegraph)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=10000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 6, 7, 8, 10, 11, 12])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset_training, dataset_validation, dataset_test, valid_indices = DataSplitter(
        training_split=0.6, validation_split=0.2, test_split=0.2, debug_output=False)(dataset, indices_check)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    dataset_training, dataset_training_extras = data_helper.convert_to_pytorch_geo(dataset_training)
    dataset_validation, dataset_validation_extras = data_helper.convert_to_pytorch_geo(dataset_validation)

    print("Finished loading in dataset")

    return dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, \
           input_feature_names, output_feature_name, valid_indices


cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, input_feature_names, \
    output_feature_name, valid_indices = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)

# GCN model here

# First hyperparams
batch_size = 32


# Next data loading
import torch.nn
import torch_geometric
from torch_geometric.data import DataLoader
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import torch.optim
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score

training_loader = DataLoader(dataset_training, batch_size=batch_size, shuffle=True)
validation_loader = DataLoader(dataset_validation, batch_size=1, shuffle=False)

num_input_features = dataset_training[0].num_node_features
num_output_features_prt = torch.max(dataset_training[0].y[:, 0]) + 1
num_output_features_put = torch.max(dataset_training[0].y[:, 1]) + 1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN(torch.nn.Module):

    def __init__(self, hidden_channels, num_layers, norm_to_use):
        super(GCN, self).__init__()

        self.norm_to_use = norm_to_use.lower()

        self.lin1 = torch.nn.Linear(num_input_features, hidden_channels)

        self.convs = torch.nn.ModuleList()
        for layer in range(num_layers):

            if norm_to_use.lower() == "graph_norm":

                self.convs.extend([
                    GCNConv(in_channels=hidden_channels, out_channels=hidden_channels, add_self_loops=True,
                            normalize=True,
                            bias=True),
                    GraphNorm(hidden_channels)
                ])

            elif norm_to_use.lower() == "dropout":

                self.convs.append(
                    GCNConv(in_channels=hidden_channels, out_channels=hidden_channels, add_self_loops=True,
                            normalize=True,
                            bias=True))

            else:
                raise Exception("GCN: unknown norm specified")

        self.lin_prt_1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.lin_prt_2 = torch.nn.Linear(hidden_channels, num_output_features_prt)

        self.lin_put_1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.lin_put_2 = torch.nn.Linear(hidden_channels, num_output_features_put)

        self.dropout = 0.5

    def forward(self, data):

        x_0, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = x_1 = self.lin1(x_0)

        step_size = 2 if self.norm_to_use == "graph_norm" else 1

        for idx in range(0, len(self.convs), step_size):

            if self.norm_to_use == "graph_norm":
                norm = self.convs[idx + 1]
                x = norm(x)
            elif self.norm_to_use == "dropout":
                x = F.dropout(x, self.dropout, training=self.training)

            conv = self.convs[idx]

            x = conv(x, edge_index, edge_weight)
            x = x.relu()

        # TODO: test

        prt_x = self.lin_prt_1(x)
        prt_x = self.lin_prt_2(prt_x)

        put_x = self.lin_put_1(x)
        put_x = self.lin_put_2(put_x)

        return F.log_softmax(prt_x, dim=1), F.log_softmax(put_x, dim=1)


for idx in range(grid_search_runner.num_permutations):

    index, parameters = grid_search_runner.get_next_permutation()

    gcn = GCN(hidden_channels=parameters["hidden_channels"], num_layers=parameters["num_layers"],
              norm_to_use=parameters["norm"]).to(device)

    criterion1 = torch.nn.NLLLoss()
    criterion2 = torch.nn.NLLLoss()
    optimizer = torch.optim.Adam(gcn.parameters())

    # Training
    running_loss = 0.0
    training_init_time = time.time()
    running_losses = []
    num_epochs_no_improvement = 10

    for epoch in range(300):  # loop over the dataset multiple times

        running_loss = 0.0
        for i, data in enumerate(training_loader, 0):

            # zero the parameter gradients
            optimizer.zero_grad()

            # TODO: add in prediction for both PrT and PuT
            # TODO: test

            # forward + backward + optimize
            outputs_prt, outputs_put = gcn(data.to(device))
            loss_prt = criterion1(outputs_prt, torch.reshape(data.y[:, 0], shape=(-1,)))
            loss_put = criterion2(outputs_prt, torch.reshape(data.y[:, 1], shape=(-1,)))
            loss = loss_prt + loss_put
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()

        running_losses.append(float(running_loss))
        print("Epoch: " + str(epoch) + " running_loss: " + str(running_loss))

        # Early stopping
        if len(running_losses) > num_epochs_no_improvement:
            min_loss = min(running_losses[:num_epochs_no_improvement])

            if min(running_losses[-num_epochs_no_improvement:]) > min_loss or \
                    math.isclose(min(running_losses[-num_epochs_no_improvement:]), min_loss, abs_tol=0.01):
                print("Early stopping due to no improvement!")
                break

    print('Finished Training in minutes: ' + str((time.time() - training_init_time)/60.0))

    # Validation
    predicted_outputs_prt = []
    true_outputs_prt = []
    predicted_outputs_put = []
    true_outputs_put = []
    post_processing = DataPostProcessorPyTorchGeo()

    # First PrT
    for data, data_extras in zip(validation_loader, dataset_validation_extras):
        # Do prediction on validation set
        _, pred = gcn(data.to(device))[0].max(dim=1)
        pred = pred.cpu()
        data = data.cpu()
        predicted_outputs_prt.append(pred)
        true_outputs_prt.append(data.y[:, 0])

    # Next PuT
    for data, data_extras in zip(validation_loader, dataset_validation_extras):
        # Do prediction on validation set
        _, pred = gcn(data.to(device))[1].max(dim=1)
        pred = pred.cpu()
        data = data.cpu()
        predicted_outputs_put.append(pred)
        true_outputs_put.append(data.y[:, 1])

    # Calculate scores PrT
    true_outputs_prt = np.concatenate(true_outputs_prt, axis=0)
    predicted_outputs_prt = np.concatenate(predicted_outputs_prt, axis=0)
    print("Validation scores PrT:")
    print(classification_report(true_outputs_prt, predicted_outputs_prt))

    # Record f1 and save model
    rec_f1_prt = f1_score(true_outputs_prt, predicted_outputs_prt, average='macro')

    # Calculate scores PuT
    true_outputs_put = np.concatenate(true_outputs_put, axis=0)
    predicted_outputs_put = np.concatenate(predicted_outputs_put, axis=0)
    print("Validation scores PuT:")
    print(classification_report(true_outputs_put, predicted_outputs_put))

    # Record f1 and save model
    rec_f1_put = f1_score(true_outputs_put, predicted_outputs_put, average='macro')

    rec_f1 = (rec_f1_prt + rec_f1_put)/2.0

    print("Validation final F1: " + str(rec_f1))

    score_dic = {
        "f1_macro": rec_f1,
        "running_losses": running_losses,
    }
    grid_search_runner.save_permutation_score_and_model(index=index, score_dictionary=score_dic, model=gcn)


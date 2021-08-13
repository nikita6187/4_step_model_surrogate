import math
import time

from sklearn.neural_network import MLPClassifier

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
logger = ExperimentLogger(os.path.abspath(__file__), grid_search=True)
sys.stdout = logger
sys.stderr = logger

grid_search_params = {
    "hidden_channels": [64, 256, 512],
}
grid_search_runner = GridSearchRunner(grid_search_params, logger=logger, verbose=True)


# DATA FORMAT:
# Node attrs to use as input: x_coord, y_coord, is_zone, employed_car, employed_no_car, workplaces,
#                             shopping, others, is_stop
# Edge attrs to use as input: bus_line, link_type, link_length, link_prt_capacity, link_prt_v0, forward, x_dir, y_dir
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
    dataset = DataLoader(path_to_pickle_dataset=r"/home/nikita/TSE/4_step_model_surrogate/experiments/data/munich_10k_linear_15_80/2021_07_28/2021_07_28_10k_munich.pickle")()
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
    dataset = DataRawPreProcessorAddEdgeDirection()(dataset)
    dataset = DataRawPreProcessorLineGraph(coord_offset=(0.01, 0.01))(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(output_attributes=["link_prt_volume",
                                                                                              "link_put_volume"])(dataset)

    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=200000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 6, 7, 8, 10, 11, 12])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset_training, dataset_validation, dataset_test, valid_indices = DataSplitter(
        training_split=0.6, validation_split=0.2, test_split=0.2, debug_output=False)(dataset, indices_check)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    training_input, training_target = data_helper.split_nodes(dataset_training)
    validation_input, validation_target = data_helper.split_nodes(dataset_validation)

    print("Finished loading in dataset")

    return training_input, training_target, validation_input, validation_target, input_feature_names, \
        output_feature_name, valid_indices

"""
cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
training_input, training_target, training_target_mask, validation_input, validation_target, \
       validation_target_mask, input_feature_names, output_feature_name, valid_indices = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)
"""
cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
training_input, training_target, validation_input, validation_target, input_feature_names, \
       output_feature_name, valid_indices = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)

# Next data loading
batch_size = 200

import torch.nn
import torch_geometric
from torch_geometric.data import DataLoader
from torch_geometric.nn.norm import GraphNorm
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
import torch.optim
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
from torch.utils.data import TensorDataset, DataLoader


print("Final preparations")

training_input_np = np.asarray(training_input)
training_target_np_full = np.asarray(training_target)

validation_input_np = np.asarray(validation_input)
validation_target_np_full = np.asarray(validation_target)

training_input_torch = torch.Tensor(training_input_np)
training_target_torch = torch.Tensor(training_target_np_full)

validation_input_torch = torch.Tensor(validation_input_np)
validation_target_torch = torch.Tensor(validation_target_np_full)

dataset_training = TensorDataset(training_input_torch, training_target_torch)
training_loader = DataLoader(dataset_training, batch_size=batch_size, shuffle=True)

dataset_validation = TensorDataset(validation_input_torch, validation_target_torch)
validation_loader = DataLoader(dataset_validation, batch_size=1, shuffle=False)

num_input_features = len(input_feature_names)
num_output_features_prt = 3
num_output_features_put = 3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# TODO: pytorch model here

class Feedforward(torch.nn.Module):

    def __init__(self, hidden_size):
        super(Feedforward, self).__init__()
        self.input_size = num_input_features
        self.hidden_size = hidden_size
        self.fc1 = torch.nn.Linear(self.input_size, self.hidden_size)
        self.fc2 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.fc3 = torch.nn.Linear(self.hidden_size, self.hidden_size)
        self.fc4 = torch.nn.Linear(self.hidden_size, self.hidden_size)

        hidden_channels = hidden_size
        self.lin_prt_1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.lin_prt_2 = torch.nn.Linear(hidden_channels, num_output_features_prt)

        self.lin_put_1 = torch.nn.Linear(hidden_channels, hidden_channels)
        self.lin_put_2 = torch.nn.Linear(hidden_channels, num_output_features_put)

    def forward(self, x):

        x = self.fc1(x)
        x = x.relu()
        x = self.fc2(x)
        x = x.relu()
        x = self.fc3(x)
        x = x.relu()
        x = self.fc4(x)
        x = x.relu()

        prt_x = self.lin_prt_1(x)
        prt_x = prt_x.relu()
        prt_x = self.lin_prt_2(prt_x)

        put_x = self.lin_put_1(x)
        put_x = put_x.relu()
        put_x = self.lin_put_2(put_x)

        return F.log_softmax(prt_x, dim=1), F.log_softmax(put_x, dim=1)


def do_prt_put_f1_validation_score(validation_loader, model, device, verbose=True):
    """
    Evaluates a model on the given validation set.

    :param validation_loader: loader instance with validation data
    :param model: Assumes that PrT is output[0], PuT output[1]
    :param device: Pytorch device instance
    :param verbose: True for more information
    :return: Returns final macro F1 score.
    """

    predicted_outputs_prt = []
    true_outputs_prt = []
    predicted_outputs_put = []
    true_outputs_put = []

    # First PrT
    for data in validation_loader:
        # Do prediction on validation set
        _, pred = model(data[0].to(device))[0].max(dim=1)
        pred = pred.cpu()
        data = data[1].cpu()
        predicted_outputs_prt.append(pred)
        true_outputs_prt.append(data[:, 0])

    # Next PuT
    for data in validation_loader:
        # Do prediction on validation set
        _, pred = model(data[0].to(device))[1].max(dim=1)
        pred = pred.cpu()
        data = data[1].cpu()
        predicted_outputs_put.append(pred)
        true_outputs_put.append(data[:, 1])

    # Calculate scores PrT
    true_outputs_prt = np.concatenate(true_outputs_prt, axis=0)
    predicted_outputs_prt = np.concatenate(predicted_outputs_prt, axis=0)

    if verbose:
        print("Validation scores PrT:")
        print(classification_report(true_outputs_prt, predicted_outputs_prt))

    # Record f1 and save model
    rec_f1_prt = f1_score(true_outputs_prt, predicted_outputs_prt, average='macro')

    # Calculate scores PuT
    true_outputs_put = np.concatenate(true_outputs_put, axis=0)
    predicted_outputs_put = np.concatenate(predicted_outputs_put, axis=0)

    if verbose:
        print("Validation scores PuT:")
        print(classification_report(true_outputs_put, predicted_outputs_put))

    # Record f1 and save model
    rec_f1_put = f1_score(true_outputs_put, predicted_outputs_put, average='macro')

    rec_f1 = (rec_f1_prt + rec_f1_put) / 2.0

    return rec_f1


for idx in range(grid_search_runner.num_permutations):

    index, parameters = grid_search_runner.get_next_permutation()

    gcn = Feedforward(hidden_size=parameters["hidden_channels"]).to(device)

    criterion1 = torch.nn.NLLLoss()
    criterion2 = torch.nn.NLLLoss()
    optimizer = torch.optim.Adam(gcn.parameters(), lr=0.01)   # TODO: try higher LR 0.01

    # Training
    running_loss = 0.0
    training_init_time = time.time()
    running_losses = []
    num_epochs_no_improvement = 10

    for epoch in range(50):  # loop over the dataset multiple times

        running_loss = 0.0
        for i, data in enumerate(training_loader, 0):

            # zero the parameter gradients
            optimizer.zero_grad()

            # gpu
            data[1] = data[1].long()

            # forward + backward + optimize
            outputs_prt, outputs_put = gcn(data[0].to(device))
            loss_prt = criterion1(outputs_prt, torch.reshape(data[1][:, 0].to(device), shape=(-1,)))
            loss_put = criterion2(outputs_prt, torch.reshape(data[1][:, 1].to(device), shape=(-1,)))
            # loss = loss_prt + loss_put
            loss = loss_prt
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()

        running_losses.append(float(running_loss))
        print("Epoch: " + str(epoch) + " running_loss: " + str(running_loss))

        # Every 10 iterations get validation score
        if epoch % 10 == 0:
            rec_f1 = do_prt_put_f1_validation_score(validation_loader, model=gcn, device=device, verbose=True)
            print("Current f1 score: " + str(rec_f1))

    print('Finished Training in minutes: ' + str((time.time() - training_init_time)/60.0))

    # Validation
    rec_f1 = do_prt_put_f1_validation_score(validation_loader, model=gcn, device=device,
                                                               verbose=True)

    print("Validation final F1: " + str(rec_f1))

    score_dic = {
        "f1_macro": rec_f1,
        "running_losses": running_losses,
    }
    grid_search_runner.save_permutation_score_and_model(index=index, score_dictionary=score_dic, model=gcn)



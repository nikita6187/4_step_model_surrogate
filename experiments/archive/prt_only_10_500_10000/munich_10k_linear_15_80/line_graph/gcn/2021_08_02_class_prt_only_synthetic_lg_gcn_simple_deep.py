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
torch.manual_seed(1337)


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
        "link_prt_volume": 0.0,  # TODO:   maybe make this the sum of incoming volumes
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
                                                                             'link_put_volume',
                                                                             'link_put_tcur_bus', 'link_put_tcur_walk',
                                                                             'headway',
                                                                             'link_put_volume_without_walk'])(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset = DataRawPreProcessorBucketIDEdges({"link_prt_volume": [10, 500, 1000000]})(dataset)
    dataset_pre_linegraph = copy.deepcopy(dataset)
    dataset = DataRawPreProcessorLineGraph(coord_offset=(0.01, 0.01))(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(output_attributes="link_prt_volume")(dataset, raw_dataset_as_extra=dataset_pre_linegraph)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=10000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 6, 7, 8, 10, 11, 12])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset_training, dataset_validation, dataset_test = DataSplitter(training_split=0.6, validation_split=0.2,
                                                                      test_split=0.2, debug_output=False)(dataset)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    dataset_training, dataset_training_extras = data_helper.convert_to_pytorch_geo(dataset_training)
    dataset_validation, dataset_validation_extras = data_helper.convert_to_pytorch_geo(dataset_validation)

    print("Finished loading in dataset")

    return dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, \
           input_feature_names, output_feature_name


dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, input_feature_names, \
output_feature_name = CacheManager(dataset_cache_folder_path="linux")(load_in_data)


# GCN model here

# First hyperparams
batch_size = 32


# Next data loading
import torch.nn
import torch_geometric
from torch_geometric.data import DataLoader
from torch_geometric.nn import GCN2Conv
import torch.nn.functional as F

training_loader = DataLoader(dataset_training, batch_size=batch_size, shuffle=True)
validation_loader = DataLoader(dataset_validation, batch_size=1, shuffle=False)

num_input_features = dataset_training[0].num_node_features
num_output_features = torch.max(dataset_training[0].y) + 1


class GCN(torch.nn.Module):

    def __init__(self, hidden_channels, num_layers, alpha, theta, dropout):
        super(GCN, self).__init__()

        self.lin1 = torch.nn.Linear(num_input_features, hidden_channels)

        self.convs = torch.nn.ModuleList()
        for layer in range(num_layers):
            self.convs.append(
                GCN2Conv(hidden_channels, alpha, theta, layer + 1, False, normalize=True))

        self.lin2 = torch.nn.Linear(hidden_channels, num_output_features)
        self.dropout = dropout

    def forward(self, data):

        x_0, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = x_1 = self.lin1(x_0)

        for conv in self.convs:
            x = F.dropout(x, self.dropout, training=self.training)
            x = conv(x, x_1, edge_index, edge_weight)
            x = x.relu()

        x = self.lin2(x)

        return F.log_softmax(x, dim=1)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
gcn = GCN(hidden_channels=64, num_layers=200, alpha=0.4, theta=0.5, dropout=0.5).to(device)

import torch.optim

criterion = torch.nn.NLLLoss()
optimizer = torch.optim.Adam(gcn.parameters())

# Training

for epoch in range(20):  # loop over the dataset multiple times

    running_loss = 0.0
    for i, data in enumerate(training_loader, 0):

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = gcn(data.to(device))
        loss = criterion(outputs, torch.reshape(data.y, shape=(-1,)))
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        if i % 5 == 0:    # print every 5 mini-batches
            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, i + 1, running_loss))
            running_loss = 0.0

print('Finished Training')

# Save model
logger.save_model_pickle(gcn)


# Validation
predicted_outputs = []
true_outputs = []
post_processing = DataPostProcessorPyTorchGeo()

for data, data_extras in zip(validation_loader, dataset_validation_extras):

    # First predict
    _, pred = gcn(data.to(device)).max(dim=1)
    pred = pred.cpu()
    data = data.cpu()
    predicted_outputs.append(pred)
    true_outputs.append(data.y)

    # For debugging
    pred_np = pred.numpy().astype(int)
    target_np = data.y.numpy().flatten().astype(int)
    diff = np.abs(target_np - pred_np)
    num_diff = np.sum(diff > 0)

    pred_np = pred_np

    # Do post processing viz
    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(data_extras["networkx_obj"],
                                                                                 data_extras["node_order"],
                                                                                 pred_np, "predicted_output")
    data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(data_extras["networkx_original"],
                                                                                      data_extras["node_order"],
                                                                                      pred_np, "predicted_output")
    post_processing.visualize_graph_pyvis(data_extras["networkx_obj"], logger.visualization_path(),
                                          node_attribute_to_be_label="is_zone",
                                          node_attribute_to_be_group="predicted_output",
                                          heading="Validation Set - Prediction on Line Graph")

    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                          node_attribute_to_be_label="is_zone",
                                          node_attribute_to_be_group="is_zone",
                                          edge_attribute_weight="predicted_output",
                                          heading="Validation Set - Prediction on True Graph")

    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                          node_attribute_to_be_label="is_zone",
                                          node_attribute_to_be_group="is_zone",
                                          edge_attribute_weight="link_prt_volume",
                                          heading="Validation Set - Targets on True Graph")


# Calculate scores
from sklearn.metrics import classification_report
true_outputs = np.concatenate(true_outputs, axis=0)
predicted_outputs = np.concatenate(predicted_outputs, axis=0)
print("Validation scores:")
print(classification_report(true_outputs, predicted_outputs))


# Training scores
predicted_outputs = []
true_outputs = []
for i, data in enumerate(training_loader, 0):

    # First predict
    _, pred = gcn(data.to(device)).max(dim=1)
    predicted_outputs.append(pred.cpu())
    true_outputs.append(data.y.cpu())

from sklearn.metrics import classification_report
true_outputs = np.concatenate(true_outputs, axis=0)
predicted_outputs = np.concatenate(predicted_outputs, axis=0)
print("Training scores:")
print(classification_report(true_outputs, predicted_outputs))

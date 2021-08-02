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
from data_importer.DataRawPreProcessorGraphSizeHistogram import DataRawPreProcessorGraphSizeHistogram
from experiments.dataset_cache.cache_manager import CacheManager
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
        "link_prt_volume": 0.0,  # TODO:   maybe make this the sum of incoming volumes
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
    dataset = DataRawPreProcessorLineGraph()(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)
    dataset, outputs = DataRawPreProcessorBucket(
        {"link_prt_volume": [10, 500, 1000000]}, delete_old_feature=True)(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter("link_prt_volume")(dataset)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=300)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 5, 6, 7, 9, 10, 11])(dataset, plot_data=False)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset_training, dataset_validation, dataset_test = DataSplitter(training_split=0.6, validation_split=0.2,
                                                                      test_split=0.2, debug_output=False)(dataset)
    print("Finished Loading data in!")

    # Final data processing
    data_helper = DataHelper()
    dataset_training = data_helper.convert_to_pytorch_geo(dataset_training)
    dataset_validation = data_helper.convert_to_pytorch_geo(dataset_validation)

    print("Finished loading in dataset")

    return dataset_training, dataset_validation


dataset_training, dataset_validation = CacheManager(dataset_cache_folder_path="linux")(load_in_data)
# Each dataset of format (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)


# GCN model here

# First hyperparams
batch_size = 32


# Next data loading
import torch
import torch.nn
import torch_geometric
from torch_geometric.data import DataLoader
from torch_geometric.nn import GCN2Conv
import torch.nn.functional as F

training_loader = DataLoader(dataset_training, batch_size=batch_size)
validation_loader = DataLoader(dataset_validation, batch_size=batch_size)

num_input_features = dataset_training[0].num_node_features
num_output_features = dataset_training[0].y.size()[1]


class GCN(torch.nn.Module):

    def __init__(self):
        super(GCN, self).__init__()

        self.lin1 = torch.nn.Linear(num_input_features, 128)
        self.conv1 = GCN2Conv(128, alpha=0.1)
        self.conv2 = GCN2Conv(128, alpha=0.1)
        self.conv3 = GCN2Conv(128, alpha=0.1)
        self.conv4 = GCN2Conv(128, alpha=0.1)
        self.conv5 = GCN2Conv(128, alpha=0.1)
        self.conv6 = GCN2Conv(128, alpha=0.1)
        self.lin2 = torch.nn.Linear(128, num_output_features)

    def forward(self, data):

        x_0, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr

        x = self.lin1(x_0)
        x = F.relu(self.conv1(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv2(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv3(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv4(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv5(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = F.relu(self.conv6(x, x_0, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = self.lin2(x)

        return F.log_softmax(x, dim=1)


gcn = GCN()

import torch.optim

criterion = torch.nn.NLLLoss()
optimizer = torch.optim.Adam(gcn.parameters())

# Training

for epoch in range(2):  # loop over the dataset multiple times

    running_loss = 0.0
    for i, data in enumerate(training_loader, 0):
        # get the inputs; data is a list of [inputs, labels]

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = gcn(data)
        loss = criterion(outputs, data.y)
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        if i % 200 == 0:    # print every 200 mini-batches
            print('[%d, %5d] loss: %.3f' %
                  (epoch + 1, i + 1, running_loss))
            running_loss = 0.0

print('Finished Training')



# Save model
logger.save_model_pickle(gcn)



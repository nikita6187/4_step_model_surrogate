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
from data_importer.DataRawPreProcessorBucketIDEdgesHierarchical import DataRawPreProcessorBucketIDEdgesHierarchical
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
    "num_ff": [3],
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

    min_pred_val = 10.0

    link_prt_buckets = [10, 100, 500, 1000, 2000, 4500]

    default_edge_fill_in_data = {
        "bus_line": True,
        "link_type": 1.0,
        "link_length": 0.0,
        "link_prt_capacity": 10000,
        "link_prt_v0": 50.0,
        "link_prt_volume": 0.0,  # TODO:   maybe make this the sum of incoming volumes
        # "link_put_volume_without_walk": 0.0,  # TODO:      maybe make this the sum of incoming volumes
        "forward": 0.0,  # TODO: make this smarter
    }

    for_node_attributes = {
        "bus_line": False,
        "link_type": -1.0,
        "link_length": 0,
        "link_prt_capacity": 0,
        "link_prt_volume_bucket": 0,
        "link_prt_volume_regr": 0.0,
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
                                                                             'link_put_volume',
                                                                             'link_put_volume_without_walk'])(dataset)
    dataset = DataRawPreProcessorCreateZoneNodes(default_edge_fill_in_data=default_edge_fill_in_data)(dataset)
    dataset = DataRawPreProcessorNormalizeAttribute(attributes_to_normalize=["x_coord", "y_coord"])(dataset)

    dataset, new_attr_bucket_names, new_attr_regr_names = DataRawPreProcessorBucketIDEdgesHierarchical(
        {"link_prt_volume": link_prt_buckets})(dataset)
    output_attrs = new_attr_bucket_names
    output_attrs.extend(new_attr_regr_names)

    dataset_pre_directgraph = copy.deepcopy(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume_bucket")(dataset)
    dataset = DataRawPreProcessorAddEdgeDirection()(dataset)
    dataset = DataRawPreProcessorDirectGraph(default_node_attributes=for_node_attributes,
                                             default_edge_attributes=for_edge_attributes)(dataset)
    dataset = DataRawPreProcessorVisualize(id_to_visualize=4, node_attribute_to_visualize="link_prt_volume_bucket")(dataset)
    dataset, input_feature_names, output_feature_name = DataNumpyConverter(
        output_attributes=output_attrs)(dataset, raw_dataset_as_extra=dataset_pre_directgraph)
    dataset = DataFinalProcessorGraphHistogram()(dataset)
    dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=10000)(dataset)
    dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 7, 8, 9, 11, 12, 13])(dataset, plot_data=False)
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

    print("Finished loading in dataset")

    return dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, \
           input_feature_names, output_feature_name, valid_indices, min_pred_val, link_prt_buckets


cache_manager = CacheManager(dataset_name=CacheManager.get_dataset_name_munich_10k_linear_15_80(),
                             dataset_cache_folder_path="linux")
dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, input_feature_names, \
    output_feature_name, valid_indices, min_pred_val, link_prt_buckets = cache_manager(load_in_data)
cache_manager.save_check_indices(valid_indices)


# GCN model here

# First hyperparams
batch_size = 10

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

num_input_features = dataset_training[0].num_node_features
num_output_features_prt_class = len(link_prt_buckets)   # TODO: check this
num_output_features_prt_regr = 1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class GCN(torch.nn.Module):

    def __init__(self, hidden_channels, num_layers, alpha, theta, num_feed_forward, dropout=0.5, embedding_dim=32):
        super(GCN, self).__init__()

        self.lin1 = torch.nn.Linear(num_input_features, hidden_channels)

        self.convs = torch.nn.ModuleList()

        for layer in range(num_layers):
            self.convs.extend([
                GraphNorm(hidden_channels),
                GCN2Conv(hidden_channels, alpha=alpha, theta=theta, layer=layer + 1, shared_weights=True,
                         normalize=True)]
            )

        self.dropout = dropout
        self.alpha = alpha

        self.linears_1 = torch.nn.ModuleList()
        for layer in range(num_feed_forward):
            self.linears_1.extend([
                torch.nn.Linear(hidden_channels, hidden_channels),
                torch.nn.Linear(hidden_channels, hidden_channels)
            ])
        self.lin_prt_2 = torch.nn.Linear(hidden_channels, num_output_features_prt_class)

        self.prt_embedding = torch.nn.Embedding(num_embeddings=num_output_features_prt_class,
                                                embedding_dim=embedding_dim,
                                                device=device)

        self.linears_2 = torch.nn.ModuleList()
        for layer in range(num_feed_forward):
            self.linears_2.extend([
                torch.nn.Linear(hidden_channels + embedding_dim, hidden_channels + embedding_dim),
                torch.nn.Linear(hidden_channels + embedding_dim, hidden_channels + embedding_dim)
            ])

        self.lin_regr_prt_2 = torch.nn.Linear(hidden_channels + embedding_dim, num_output_features_prt_regr)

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

        x_final = x

        # make the prt classification
        for idx in range(0, len(self.linears_1), 2):
            prev_x = x
            x = self.linears_1[idx](x)
            x = x.relu()

            x = self.linears_1[idx + 1](x)
            x = (1 - self.alpha) * x + (self.alpha * prev_x)

            x = x.relu()
        prt_x = self.lin_prt_2(x)
        prt_classification = F.log_softmax(prt_x, dim=1)

        # get Prt classification embedding, and concat it to all nodes

        if self.training:
            # During training use true labels as input for regression for faster convergence
            prt_argmax = data.y[:, 0].to(torch.long)
        else:
            # During inference, predict bucket internally
            prt_argmax = torch.argmax(prt_classification, dim=1)

        # Get embedding from true labels and concat to prev output
        prt_class_embedding = self.prt_embedding(prt_argmax)
        prt_regr_x = torch.cat([x_final, prt_class_embedding], dim=1)

        # get PrT regression (using tanh due to data being -1 to 1)
        for idx in range(0, len(self.linears_2), 2):
            prev_x = prt_regr_x
            prt_regr_x = self.linears_2[idx](prt_regr_x)
            prt_regr_x = prt_regr_x.relu()

            prt_regr_x = self.linears_2[idx + 1](prt_regr_x)
            prt_regr_x = (1 - self.alpha) * prt_regr_x + (self.alpha * prev_x)

            prt_regr_x = prt_regr_x.relu()

        prt_regr_x = self.lin_regr_prt_2(prt_regr_x)
        prt_regr = prt_regr_x.tanh()

        return prt_classification, prt_regr


try:
    for idx in range(grid_search_runner.num_permutations):
        index, parameters = grid_search_runner.get_next_permutation()

        gcn = GCN(hidden_channels=parameters["hidden_channels"], num_layers=parameters["num_layers"],
                  alpha=0.1, theta=1.5, num_feed_forward=parameters["num_ff"]).to(device)
        gcn.train()

        criterion1 = torch.nn.NLLLoss()
        criterion2 = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(gcn.parameters(), lr=0.0005)

        # Training
        running_loss = 0.0
        training_init_time = time.time()
        running_losses = []
        running_losses_class = 0.0
        running_losses_regr = 0.0
        running_maes = []
        num_epochs_no_improvement = 10

        for epoch in range(300):  # loop over the dataset multiple times

            running_loss = 0.0
            running_losses_class = 0.0
            running_losses_regr = 0.0

            for i, data in enumerate(training_loader, 0):
                # zero the parameter gradients
                optimizer.zero_grad()

                # forward + backward + optimize
                outputs_prt_class, outputs_prt_regr = gcn(data.to(device))

                # take values which are <10 veh/h, and mask them out
                final_mask = data.mask.to(torch.bool)

                # Apply mask
                outputs_prt_class = torch.squeeze(outputs_prt_class[final_mask, :])
                outputs_prt_regr = torch.squeeze(outputs_prt_regr[final_mask, :])
                y = data.y[final_mask]

                loss_prt_class = criterion1(outputs_prt_class, y[:, 0].to(torch.long))
                loss_prt_regr = criterion2(outputs_prt_regr, y[:, 1])

                loss = loss_prt_class + loss_prt_regr
                loss.backward()
                optimizer.step()

                # print statistics
                running_loss += loss.item()
                running_losses_class += loss_prt_class.item()
                running_losses_regr += loss_prt_regr.item()

            running_loss = running_loss / len(training_loader)
            running_losses.append(float(running_loss))
            print("Epoch: " + str(epoch) + " running_loss: " + str(running_loss) + " \t Classification loss: " +
                  str(running_losses_class / len(training_loader)) + " \t Regression loss: " +
                  str(running_losses_regr / len(training_loader)))

            # Every 10 iterations get validation score
            if epoch % 10 == 0:

                # validation runner
                def validation(min_pred_value_to_use, eval_mode=True):
                    rec_mae = grid_search_runner.do_hierarchical_regr_mae_prt_validation_score_direct_graph(
                        validation_loader, model=gcn,
                        device=device, verbose=True,
                        dataset_validation_extras=dataset_validation_extras,
                        logger=logger,
                        visualizations=False,
                        mask_below_val=min_pred_value_to_use,
                        buckets=link_prt_buckets,
                        eval_mode=eval_mode)
                    return rec_mae

                # first print out version without any min pred value
                print("Full Validation Eval:")
                validation(min_pred_value_to_use=0.0)

                # next print version in training mode to check how well regression is working, if the classification
                # were perfect
                print("Validation for targets >10 veh/h Training Mode (OVEROPTIMISTIC, do not use for evaluation):")
                validation(min_pred_value_to_use=min_pred_val, eval_mode=False)

                # Next to validation only with >10.0 veh/h targets
                print("Validation for targets >10 veh/h - Used for model eval")
                rec_mae = validation(min_pred_value_to_use=min_pred_val)

                running_maes.append(rec_mae)
                print("Current MAE score: " + str(rec_mae))

                # Save model if its good
                if min(running_maes) == rec_mae:
                    logger.save_model_pickle(gcn, model_appendix=str(index) + "_running_backup")

            # Early stopping
            if len(running_losses) > 2 * num_epochs_no_improvement:
                min_loss = min(running_losses[:num_epochs_no_improvement])

                if min(running_losses[-num_epochs_no_improvement:]) > min_loss or \
                        math.isclose(min(running_losses[-num_epochs_no_improvement:]), min_loss, abs_tol=0.001):
                    print("Early stopping due to no improvement!")
                    break

        print('Finished Training in minutes: ' + str((time.time() - training_init_time) / 60.0))

        # Validation, take min of all epochs
        rec_mae = float(min(running_maes))

        print("Validation final MAE: " + str(rec_mae))

        score_dic = {
            "mae": rec_mae,
            "running_losses": running_losses,
            "running_mae": running_maes,
        }
        grid_search_runner.save_permutation_score_and_model(index=index, score_dictionary=score_dic, model=gcn)

except Exception as e:
    traceback.print_exc()
    os.system('systemctl poweroff')

os.system('systemctl poweroff')




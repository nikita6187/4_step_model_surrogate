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

# Bucket 2: go in steps of 25 from 0 to 500, steps of 50 from 500 to 1500, steps of 100 from 1500 to 2000, rest in steps
# of 500
bucket_2 = list(range(25, 300, 25))
bucket_2.extend(list(range(300, 1000, 50)))
bucket_2.extend(list(range(1000, 2000, 100)))
bucket_2.extend(list(range(2000, 4501, 500)))

grid_search_params = {
    "num_res_feed_forward_layers": [3],
    "link_put_volume_buckets": [bucket_2],
}
grid_search_runner = GridSearchRunner(grid_search_params, logger=logger, verbose=True)



try:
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

            link_put_volume_buckets = parameters["link_put_volume_buckets"]

            # Process multi dataset valid indices
            assert indices_check is not None, "Loading data: need external indices from Munich dataset!"
            indices_check = [indices_check[0], indices_check[1], indices_check[2]]
            indices_check[0] = None
            dataset_index_for_validation = 0
            indices_check[1] = [(dataset_index_for_validation, x) for x in indices_check[1]]
            indices_check[2] = [(dataset_index_for_validation, x) for x in indices_check[2]]

            # Insert min_pred_val to be bucket, and then ignore during training
            link_put_volume_buckets.insert(0, min_pred_val)

            link_prt_volume_buckets = [10, 500, 1000000]  # Not used right now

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
            dataset_paths = [r"/home/nikita/TSE/4_step_model_surrogate/experiments/data/munich_10k_linear_15_80/2021_07_28/2021_07_28_10k_munich.pickle",
                             r"/home/nikita/TSE/4_step_model_surrogate/experiments/data/synthetic_10k/2021_07_29/2021_07_29_10k_synthetic.pickle"]

            dataset = DataLoader(path_to_pickle_dataset=dataset_paths)()
            # dataset = DataRawPreProcessorGraphSizeHistogram()(dataset)
            dataset = DataRawPreProcessorRemoveAttributes(
                node_attributes_to_remove=["num_links", "pax_board", "pax_alight",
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
            dataset = DataRawPreProcessorBucketIDEdges({"link_prt_volume": link_prt_volume_buckets,
                                                        "link_put_volume_without_walk": link_put_volume_buckets})(dataset)
            # dataset = DataRawPreProcessorVisualize(id_to_visualize=(0, 4), node_attribute_to_visualize="link_prt_volume")(dataset)
            dataset = DataRawPreProcessorAddEdgeDirection()(dataset)
            dataset = DataRawPreProcessorDirectGraph(default_node_attributes=for_node_attributes,
                                                     default_edge_attributes=for_edge_attributes)(dataset)
            # dataset = DataRawPreProcessorVisualize(id_to_visualize=(0, 4), node_attribute_to_visualize="link_prt_volume")(dataset)
            dataset, input_feature_names, output_feature_name = DataNumpyConverter(
                output_attributes=["link_prt_volume",
                                   "link_put_volume_without_walk"])(dataset,
                                                                    raw_dataset_as_extra=dataset_pre_directgraph,
                                                                    ram_saving=True)
            # dataset = DataFinalProcessorGraphHistogram()(dataset)
            dataset = DataFinalProcessorRemoveTooLargeGraphs(max_graph_size=10000)(dataset)
            dataset = DataFinalProcessorStandardizeInputs(dims_to_use=[1, 2, 7, 8, 9, 11, 12, 13])(dataset,
                                                                                                   plot_data=False)
            # dataset = DataFinalProcessorGraphHistogram()(dataset)

            # add multi indices processing
            indices_check[0] = [x[0] for x in dataset if x[0] not in indices_check[1] and x[0] not in indices_check[2]]

            dataset_training, dataset_validation, dataset_test, valid_indices = DataSplitter(
                training_split=0.6, validation_split=0.2, test_split=0.2, debug_output=False)(dataset, indices_check)
            print("Finished Loading data in!")

            # Final data processing
            data_helper = DataHelper()
            dataset_training, dataset_training_extras = data_helper.convert_to_pytorch_geo_node_mask(dataset_training,
                                                                                                     zone_adj_matrix=False)
            dataset_validation, dataset_validation_extras = data_helper.convert_to_pytorch_geo_node_mask(dataset_validation,
                                                                                                     zone_adj_matrix=False)

            print("Finished loading in dataset")

            return dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, \
                   input_feature_names, output_feature_name, valid_indices, min_pred_val, link_put_volume_buckets,\
                   bucket_to_ignore


        cache_manager = CacheManager(
            dataset_name=CacheManager.get_dataset_name_combined_munich_synthetic_10k_linear_15_80(),
            dataset_cache_folder_path="linux")
        dataset_training, dataset_training_extras, dataset_validation, dataset_validation_extras, input_feature_names, \
            output_feature_name, valid_indices, min_pred_val, link_put_volume_buckets, \
            bucket_to_ignore = cache_manager(load_in_data,
                                             force_fresh_load=True)  # We have to load in fresh, due to buckets
        cache_manager.save_check_indices(valid_indices)

        print("Final buckets: " + str(link_put_volume_buckets))

        print("Finished data loading, now model specification")

        # First hyperparams
        batch_size = 11

        # Next data loading
        import torch.nn
        import torch_geometric
        from torch_geometric.data import DataLoader
        from torch_geometric.nn import GATv2Conv, GCN2Conv, GraphNorm
        import torch.nn.functional as F
        import torch.optim
        from sklearn.metrics import classification_report
        from sklearn.metrics import f1_score

        num_input_features = dataset_training[0].num_node_features
        num_output_features_put = len(link_put_volume_buckets)
        # num_output_features_prt = torch.max(dataset_training[0].y[:, 1]) + 1

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        dataset_training = [x.to(device) for x in dataset_training]
        training_loader = DataLoader(dataset_training, batch_size=batch_size, shuffle=True)
        validation_loader = DataLoader(dataset_validation, batch_size=1, shuffle=False)

        class GCN(torch.nn.Module):
            """
            Hyperparameters based on
            """

            def __init__(self, num_res_feed_forward=3, hidden_channels_gat=128, hidden_channels_gcn=512, num_layers_gat=10,
                         num_layers_gcn=60, dropout=0.25,
                         num_heads=2, alpha=0.1, theta=1.5):
                super(GCN, self).__init__()

                self.lin0 = torch.nn.Linear(num_input_features, hidden_channels_gcn)
                self.lin1 = torch.nn.Linear(num_input_features, hidden_channels_gat)
                self.gats = torch.nn.ModuleList()

                # averaging the heads instead!
                for layer in range(num_layers_gat):
                    self.gats.extend([
                        GraphNorm(hidden_channels_gat),
                        GATv2Conv(in_channels=hidden_channels_gat, out_channels=hidden_channels_gat, heads=num_heads,
                                  concat=False, add_self_loops=True),
                    ])

                self.lin_conv = torch.nn.Linear(hidden_channels_gat, hidden_channels_gcn)

                self.convs = torch.nn.ModuleList()
                for layer in range(num_layers_gcn):
                    self.convs.extend([
                        GraphNorm(hidden_channels_gcn),
                        GCN2Conv(hidden_channels_gcn, alpha=alpha, theta=theta, layer=layer + 1,
                                 shared_weights=True, normalize=True)
                        ]
                    )

                self.dropout = dropout
                self.alpha = alpha

                self.linears = torch.nn.ModuleList()
                for layer in range(num_res_feed_forward):
                    self.linears.extend([
                        torch.nn.Linear(hidden_channels_gcn, hidden_channels_gcn),
                        torch.nn.Linear(hidden_channels_gcn, hidden_channels_gcn)
                    ]
                    )

                self.lin_prt_final = torch.nn.Linear(hidden_channels_gcn, num_output_features_put)

            def forward(self, data):

                x_0, edge_index, edge_weight = data.x, data.edge_index, data.edge_attr
                zone_edge_index, zone_edge_weight = data.zone_edge_index, data.zone_edge_weight

                x_1 = self.lin0(x_0)  # Used later by GCN2
                x = x_1_gat = self.lin1(x_0)

                # First apply GATs on the zone layers
                for idx in range(0, len(self.gats), 2):
                    norm = self.gats[idx]
                    conv = self.gats[idx + 1]

                    # we add connection to initial layer (as in GCN2) to allow deep networks
                    x = F.dropout(x, p=self.dropout, training=self.training)
                    x = conv(x, zone_edge_index)
                    x = (1 - self.alpha) * x + self.alpha * x_1_gat
                    x = norm(x, batch=data.batch)
                    x = x.relu()

                # Convert sizes
                x = self.lin_conv(x)

                # Then apply GCNs to full graph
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

                return F.log_softmax(prt_x, dim=1)

        gcn = GCN(num_res_feed_forward=parameters["num_res_feed_forward_layers"]).to(device)
        gcn.train()

        criterion1 = torch.nn.NLLLoss()
        optimizer = torch.optim.Adam(gcn.parameters(), lr=0.0003)

        # Training
        running_loss = 0.0
        training_init_time = time.time()
        running_losses = []
        running_f1s = []
        num_epochs_no_improvement = 10
        print("Starting training")

        # Check if we can load
        default_model = (gcn, optimizer)
        ret_model, epoch_start = grid_search_runner.load_iteration_model(index=index, default_model=default_model)
        gcn, optimizer = ret_model
        gcn = gcn.to(device)

        for epoch in range(epoch_start, 300):  # loop over the dataset multiple times

            running_loss = 0.0
            for i, data in enumerate(training_loader, 0):
                # zero the parameter gradients
                optimizer.zero_grad()

                # forward + backward + optimize
                outputs_prt = gcn(data.to(device))

                # ignore values <= 10 veh/h (i.e. bucket_to_ignore)

                # Apply mask
                mask_low_vals = torch.ne(data.y[:, 1], bucket_to_ignore)
                final_mask = torch.logical_and(mask_low_vals, data.mask.to(torch.bool))
                outputs_prt = outputs_prt[final_mask, :]

                y = torch.reshape(data.y[:, 1], shape=(-1,))[final_mask]

                loss_prt = criterion1(outputs_prt, y)
                loss = loss_prt
                loss.backward()
                optimizer.step()

                # print statistics
                running_loss += loss.item()

            running_loss = running_loss / len(training_loader)
            running_losses.append(float(running_loss))
            print("Epoch: " + str(epoch) + " running_loss: " + str(running_loss))

            # Every 10 iterations get validation score
            if epoch % 10 == 0:

                # validation runner
                def validation():
                    rec_f1 = grid_search_runner.do_put_f1_validation_score_direct_graph(validation_loader, model=gcn,
                                                                                        device=device,
                                                                                        verbose=True,
                                                                                        visualizations=False,
                                                                                        dataset_validation_extras=dataset_validation_extras,
                                                                                        logger=logger,
                                                                                        bucket_to_ignore=bucket_to_ignore,
                                                                                        buckets=link_put_volume_buckets)
                    return rec_f1

                print("Full Validation Eval:")
                rec_f1 = validation()

                running_f1s.append(rec_f1)
                print("Current F1 score: " + str(rec_f1))

                # Save backup model
                grid_search_runner.save_iteration_model(index=index, epoch=epoch, model=(gcn, optimizer))

                # Save model if its good
                if max(running_f1s) == rec_f1:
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
        rec_f1 = float(max(running_f1s))

        print("Validation final F1: " + str(rec_f1))

        score_dic = {
            "f1": rec_f1,
            "running_losses": running_losses,
            "running_f1s": running_f1s,
        }
        grid_search_runner.save_permutation_score_and_model(index=index, score_dictionary=score_dic, model=gcn)

except Exception as e:
    traceback.print_exc()
    # os.system('systemctl poweroff')

# os.system('systemctl poweroff')


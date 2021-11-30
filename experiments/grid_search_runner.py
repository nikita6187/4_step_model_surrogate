import time

import numpy as np
import itertools
import sys
import statsmodels.api as sm

import torch
from matplotlib import pyplot as plt
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error, r2_score, \
    mean_absolute_percentage_error
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

from data_importer.DataPostProcessorPyTorchGeo import DataPostProcessorPyTorchGeo
from experiments.experiment_logger import ExperimentLogger


class GridSearchRunner:

    def __init__(self, parameter_dictionary, logger, verbose=False):
        """
        Init the grid search runner.
        :param parameter_dictionary: Dictionary of which parameters to try out. Each key should be a list of parameters
        to consider. The keys provided will also be the ones given back to be used.  Example:
        ```
        parameter_dictionary = {
            "num_layers": [2, 8, 10],
            "alpha": [0.1, 0.001],
        }

        Provides instances e.g.:
        parameters_to_use = {"num_layer": 2, "alpha": 0.1}
        ```
        :param logger: The experiment logger instance
        :param verbose: Whether to provide running information
        """
        self.parameter_dictionary = parameter_dictionary
        self.logger = logger
        self.verbose = verbose

        np.set_printoptions(threshold=sys.maxsize)

        self.num_permutations = np.prod([len(self.parameter_dictionary[k]) for k in self.parameter_dictionary.keys()])
        self._permutation_dictionary_keys = list(self.parameter_dictionary.keys())

        temp_list = []
        for key in self._permutation_dictionary_keys:
            temp_list.append(self.parameter_dictionary[key])

        self._raw_permutations = list(itertools.product(*temp_list))

        # oading logic
        self.save_dictionary_name = "results_dic"

        if self.logger.check_dictionary_exists(self.save_dictionary_name):
            self.save_dictionary = self.logger.load_dictionary(self.save_dictionary_name)

            print("\n Continue run (y) or do next permutation in grid (n)? (y/n)")
            continue_run = input()
            continue_run = continue_run.lower() == "y"

            if continue_run:
                self.current_index = int(self.save_dictionary["running_index"])
            else:
                self.current_index = int(self.save_dictionary["running_index"]) + 1
        else:
            self.current_index = 0
            self.save_dictionary = {}

    def get_next_permutation(self):

        if self.verbose:
            print("Current iteration: " + str(self.current_index + 1) + " / " + str(self.num_permutations))

        # Create perm dictionary
        next_perm = self._raw_permutations[self.current_index]
        new_dic = {}
        for key, idx in zip(self._permutation_dictionary_keys, range(len(self._permutation_dictionary_keys))):
            new_dic[key] = next_perm[idx]

        # Add dictionary to save later
        self.save_dictionary[self.current_index] = new_dic

        self.current_index += 1
        return self.current_index - 1, new_dic

    def save_permutation_score_and_model(self, index, score_dictionary, model):
        # save model
        self.logger.save_model_pickle(model, model_appendix=str(index))

        # ave scores and perm in dictionary
        self.save_dictionary[index]["scores"] = score_dictionary
        self.save_dictionary["running_index"] = index

        # save scores locally
        self.logger.save_dictionary(name=self.save_dictionary_name, data=self.save_dictionary)

    def save_iteration_model(self, index, epoch, model):

        print("Saving epoch backup model - " + str(epoch))

        # save model
        self.logger.save_model_pickle(model, model_appendix=str(index) + "_running_epoch_backup")

        # save meta data
        self.save_dictionary["running_index"] = index
        self.save_dictionary["running_epoch"] = epoch

        # save scores locally
        self.logger.save_dictionary(name=self.save_dictionary_name, data=self.save_dictionary)

    def load_iteration_model(self, index, default_model):

        # check if backup model exists
        if "running_epoch" in self.save_dictionary.keys():
            # load it
            current_epoch = self.save_dictionary["running_epoch"] + 1

            print("Loading model from epoch: " + str(current_epoch))

            model = self.logger.load_model_pickle(model_appendix=str(index) + "_running_epoch_backup")
        else:
            # else provide defaults back
            print("No model found, starting from 0")
            current_epoch = 0
            model = default_model

        return model, current_epoch


    def do_prt_put_f1_validation_score(self, validation_loader, model, device, verbose=True):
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
            _, pred = model(data.to(device))[0].max(dim=1)
            pred = pred.cpu()
            data = data.cpu()
            predicted_outputs_prt.append(pred)
            true_outputs_prt.append(data.y[:, 0])

        # Next PuT
        for data in validation_loader:
            # Do prediction on validation set
            _, pred = model(data.to(device))[1].max(dim=1)
            pred = pred.cpu()
            data = data.cpu()
            predicted_outputs_put.append(pred)
            true_outputs_put.append(data.y[:, 1])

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

    def do_prt_f1_validation_score(self, validation_loader, model, device, verbose=True, visualizations=False,
                                   dataset_validation_extras=None, logger=None):
        """
        NOTE: THIS IS FOR LINEGRAPH CONVERSION!
        Evaluates a model on the given validation set, looking online at the PrT results (index 0).

        :param validation_loader: loader instance with validation data, contains both PrT (index 0), and PuT (index 1).
        :param model: Assumes that PrT is output
        :param device: Pytorch device instance
        :param verbose: True for more information
        :param visualizations: Set to true to visualize after each example.
        :param dataset_validation_extras: List of dictionaries with extra information, used for visualizations
        :param logger: experiment_logger instance.
        :return: Returns final macro F1 score.
        """

        predicted_outputs_prt = []
        true_outputs_prt = []

        post_processing = DataPostProcessorPyTorchGeo()

        # First PrT
        for idx, data in zip(range(len(validation_loader)), validation_loader):
            # Do prediction on validation set
            _, pred = model(data.to(device)).max(dim=1)
            pred = pred.cpu()
            data = data.cpu()
            y = data.y[:, 0]

            predicted_outputs_prt.append(pred)
            true_outputs_prt.append(y)

            # Do visualizations
            if visualizations:
                # Do post processing viz
                data_extras = dataset_validation_extras[idx]
                pred_np = pred.numpy().astype(int)

                data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                    data_extras["networkx_obj"],
                    data_extras["node_order"],
                    pred_np, "predicted_output")
                data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(
                    data_extras["networkx_original"],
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

        # Calculate scores PrT
        true_outputs_prt = np.concatenate(true_outputs_prt, axis=0)
        predicted_outputs_prt = np.concatenate(predicted_outputs_prt, axis=0)

        if verbose:
            print("Validation scores PrT:")
            print(classification_report(true_outputs_prt, predicted_outputs_prt))

        # Record f1 and save model
        rec_f1_prt = f1_score(true_outputs_prt, predicted_outputs_prt, average='macro')

        return rec_f1_prt

    def _f1_validation_score_direct_graph(self, dimension, validation_loader, model, device, verbose=True,
                                          visualizations=False, dataset_validation_extras=None, logger=None,
                                          vis_edge_attr_weight="link_prt_volume", bucket_to_ignore=None,
                                          buckets=None, plots=False, skip_classification=False,
                                          min_pred_value=None, y_scale=None, return_edge_details=False):
        """
        NOTE: THIS IS FOR DIRECT GRAPH CONVERSION!
        Evaluates a model on the given validation set, looking online at the PrT results (index 0).

        :param validation_loader: loader instance with validation data, contains both PrT (index 0), and PuT (index 1).
        :param model: Assumes that PrT is output
        :param device: Pytorch device instance
        :param verbose: True for more information
        :param visualizations: Set to true to visualize after each example.
        :param dataset_validation_extras: List of dictionaries with extra information, used for visualizations
        :param logger: experiment_logger instance.
        :param bucket_to_ignore: if not None, ignores the values of predictions where the targets are with this id
        :param buckets: list of bucket values. If provided, adds statistics from regression such as MAE
        :param plots: If set to true, will produce various plots to better analyze the output of the model.
        :param skip_classification: If set to true, will skip all classification evaluation.
        :param min_pred_value: If set to a value, only samples with targets over this value will be evaluated
        :param if y scale is not set to None, scale y outputs using this. Only if skip_classification = True
        :param return_edge_details: Whether to also return edge details.
        :return: Returns final macro F1 score.
        """

        predicted_outputs_prt = []
        true_outputs_prt = []

        # Use for getting true values and calculating regression type statistics
        predicted_outputs_values = []
        predicted_outputs_values_weighted = []
        true_outputs_prt_values = []
        predicted_outputs_values_weighted_detailed = []
        graph_sizes = []

        # Pre-process buckets
        if buckets is not None:
            buckets_average = []
            for idx in range(len(buckets)):
                upper_bound = buckets[idx]
                lower_bound = 0 if idx == 0 else buckets[idx - 1]
                buckets_average.append((upper_bound + lower_bound) / 2.0)
            buckets_average = np.asarray(buckets_average)

        post_processing = DataPostProcessorPyTorchGeo()

        model.eval()

        # Get values
        with torch.no_grad():
            for idx, data in zip(range(len(validation_loader)), validation_loader):
                # Do prediction on validation set
                out = model(data.to(device))

                _, pred = out.max(dim=1)
                confidence_intervals = np.round(torch.exp(out).cpu().numpy() * 100)  # Apply exp to get probabilities
                pred = pred.cpu()
                data = data.cpu()
                y = data.y[:, dimension]

                data.mask = data.mask.to(torch.bool)
                pred_masked_init = pred[data.mask]
                y_masked_init = y[data.mask]
                graph_sizes.append(np.sum(~data.mask.cpu().numpy()))

                # apply bucket_to_ignore
                if bucket_to_ignore is not None:
                    if skip_classification:
                        if y_scale is not None:
                            y_masked_check = y_masked_init * y_scale
                        else:
                            y_masked_check = y_masked_init
                        new_mask = torch.gt(y_masked_check, min_pred_value)
                    else:
                        new_mask = torch.ne(y_masked_init, bucket_to_ignore)
                    y_masked = y_masked_init[new_mask]
                    pred_masked = pred_masked_init[new_mask]
                else:
                    y_masked = y_masked_init
                    pred_masked = pred_masked_init

                predicted_outputs_prt.append(pred_masked)
                true_outputs_prt.append(y_masked)

                # Calculate true values if provided
                if buckets is not None:
                    data_extras = dataset_validation_extras[idx]
                    pred_np = pred.cpu().numpy().astype(int)
                    y_cpu_raw = y.cpu().numpy()
                    y_cpu = y.cpu().numpy().astype(int)

                    # Get original target values
                    if skip_classification:
                        if y_scale is not None:
                            y_vals_regr = y_masked.numpy() * y_scale
                        else:
                            y_vals_regr = y_masked.numpy()
                        true_outputs_prt_values.extend(y_vals_regr.tolist())
                    else:
                        for node_idx in range(y_cpu.shape[0]):
                            if node_idx in data_extras["original_nodes_to_edges"]:
                                # Ignore buckets
                                if bucket_to_ignore is not None and y_cpu[node_idx] == bucket_to_ignore:
                                    continue

                                u, v = data_extras["original_nodes_to_edges"][node_idx]
                                edge_attr_name = "link_prt_volume" if dimension == 0 else "link_put_volume_without_walk"
                                true_outputs_prt_values.append(
                                    data_extras[edge_attr_name][(u, v)])

                    # Also get average of predictions
                    for node_idx in range(pred_np.shape[0]):
                        if skip_classification:
                            if min_pred_value is not None and y_cpu_raw[node_idx] * y_scale <= min_pred_value:
                                continue
                        else:
                            if bucket_to_ignore is not None and y_cpu[node_idx] == bucket_to_ignore:
                                continue
                        upper_bound = buckets[pred_np[node_idx]]
                        lower_bound = 0 if pred_np[node_idx] == 0 else buckets[pred_np[node_idx] - 1]
                        predicted_outputs_values.append((upper_bound + lower_bound)/2.0)  # Use average of bucket

                    # get weighted average predictions
                    out = out.cpu().numpy()
                    if skip_classification:
                        if min_pred_value is not None:
                            rows_to_select = y_cpu_raw * y_scale > min_pred_value
                            out = out[rows_to_select]
                    else:
                        if bucket_to_ignore is not None:
                            rows_to_select = y_cpu != bucket_to_ignore
                            out = out[rows_to_select, :]
                    output_distribution = np.exp(out)
                    buckets_average_extra_dim = np.expand_dims(buckets_average, axis=0)
                    output_weighted = np.multiply(output_distribution, buckets_average_extra_dim)
                    output_weighted = np.sum(output_weighted, axis=1, keepdims=False)
                    predicted_outputs_values_weighted.extend(output_weighted.tolist())

                    # get details for predicted_outputs_values_weighted_detailed
                    if not skip_classification:
                        if "networkx_original" in data_extras:

                            curr_index = 0
                            for node_idx in range(pred_np.shape[0]):
                                # Indexing
                                if bucket_to_ignore is not None and y_cpu[node_idx] == bucket_to_ignore:
                                    continue

                                # get appropriate data
                                u, v = data_extras["original_nodes_to_edges"][node_idx]
                                edge_data = data_extras["networkx_original"].get_edge_data(u, v)
                                predicted_outputs_values_weighted_detailed.append((data_extras[edge_attr_name][(u, v)],
                                                                                   output_weighted[curr_index],
                                                                                  edge_data))

                                # More indexing
                                curr_index += 1

                # Do visualizations
                if visualizations:
                    # Do post processing viz
                    data_extras = dataset_validation_extras[idx]
                    pred_np = pred.numpy().astype(int)

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        pred_np,
                        "predicted_output")

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        data.mask,
                        "mask")

                    # add to original
                    original_edges = []
                    for node_idx in range(pred_np.shape[0]):
                        if node_idx in data_extras["original_nodes_to_edges"]:
                            u, v = data_extras["original_nodes_to_edges"][node_idx]
                            original_edges.append((u, v))

                    data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(
                        data_extras["networkx_original"],
                        original_edges,
                        pred_np[data.mask],
                        "predicted_output")

                    data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(
                        data_extras["networkx_original"],
                        original_edges,
                        confidence_intervals[data.mask, :],
                        "predicted_output_distribution")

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
                                                          edge_attribute_weight=vis_edge_attr_weight,
                                                          heading="Validation Set - Targets on True Graph")

        # Calculate scores PrT
        true_outputs_prt = np.concatenate(true_outputs_prt, axis=0)
        predicted_outputs_prt = np.concatenate(predicted_outputs_prt, axis=0)

        # If given, calculate regression scores, assuming the middle of each bucket
        if buckets is not None:
            true_outputs_prt_values = np.asarray(true_outputs_prt_values)
            predicted_outputs_values = np.asarray(predicted_outputs_values)
            predicted_outputs_prt_weighted = np.asarray(predicted_outputs_values_weighted)

            def within_n_percent_error(true, prediction, n=0.1):
                mask = true > 1.0  # Only select those which aren't small values, as they perturbate the output
                true = true[mask]
                prediction = prediction[mask]
                difference = np.abs(true - prediction)
                error = difference / true
                error_within_n = np.sum(error < n)
                total_num = error.shape[0]
                return error_within_n / total_num

            def within_n_prediction(true, prediction, n=50):
                difference = np.abs(true - prediction)
                within_n = difference <= n
                within = np.sum(within_n)
                total_num = true.shape[0]
                perc_within_n = within/total_num
                return perc_within_n

            def within_n_error_or_prediction(true, prediction, n_error=0.1, n_value=50):
                mask = true > 1.0  # Only select those which aren't small values, as they perturbate the output
                difference = np.abs(true - prediction)
                error = difference[mask] / true[mask]
                selection_error = error < n_error
                selection_diff = difference <= n_value
                selection_final = selection_error | selection_diff[mask]
                error_within_n = np.sum(selection_final)
                total_num = error.shape[0]
                error_final = error_within_n / total_num
                return error_final

            # Record MAE
            rec_mae = mean_absolute_error(true_outputs_prt_values, predicted_outputs_values)
            rec_mse = mean_squared_error(true_outputs_prt_values, predicted_outputs_values, squared=True)
            rec_rmse = mean_squared_error(true_outputs_prt_values, predicted_outputs_values, squared=False)
            rec_r2 = r2_score(true_outputs_prt_values, predicted_outputs_values)
            rec_mape = mean_absolute_percentage_error(true_outputs_prt_values, predicted_outputs_values)
            rec_within_10_perc = within_n_percent_error(true_outputs_prt_values, predicted_outputs_values, n=0.1)
            rec_within_50_veh_h = within_n_prediction(true_outputs_prt_values, predicted_outputs_values, n=50)
            rec_within_50_veh_h_or_10_perc = within_n_error_or_prediction(true_outputs_prt_values,
                                                                          predicted_outputs_values, n_error=0.1,
                                                                          n_value=50)

            # get weighted MAE
            rec_mae_weighted = mean_absolute_error(true_outputs_prt_values, predicted_outputs_prt_weighted)
            rec_within_10_perc_weighted = within_n_percent_error(true_outputs_prt_values,
                                                                 predicted_outputs_prt_weighted, n=0.1)
            rec_r2_weighted = r2_score(true_outputs_prt_values, predicted_outputs_prt_weighted)
            rec_mape_weighted = mean_absolute_percentage_error(true_outputs_prt_values, predicted_outputs_prt_weighted)
            rec_within_50_veh_h_weighted = within_n_prediction(true_outputs_prt_values, predicted_outputs_prt_weighted,
                                                               n=50)
            rec_within_50_veh_h_or_10_perc_weighted = within_n_error_or_prediction(true_outputs_prt_values,
                                                                                   predicted_outputs_prt_weighted,
                                                                                   n_error=0.1,
                                                                                   n_value=50)

        if verbose:

            if not skip_classification:
                print("Confusion Matrix:")
                print(confusion_matrix(true_outputs_prt, predicted_outputs_prt))

                print("Validation scores PrT:")
                print(classification_report(true_outputs_prt, predicted_outputs_prt))

            if buckets is not None:
                print("True outputs")
                ExperimentLogger.print_histogram(true_outputs_prt_values)

                print("Predicted outputs")
                ExperimentLogger.print_histogram(predicted_outputs_values)

                print("Weighted Predicted outputs")
                ExperimentLogger.print_histogram(predicted_outputs_prt_weighted)

                print("MAE: " + str(rec_mae))
                print("MSE: " + str(rec_mse))
                print("RMSE: " + str(rec_rmse))
                print("R^2: " + str(rec_r2))
                print("MAPE: " + str(rec_mape))
                print("% of non-zero samples within 10 percent error:" + str(rec_within_10_perc))
                print("% of samples within 50 veh/h error:" + str(rec_within_50_veh_h))
                print("% of samples within 50 veh/h or 10 percent error: " + str(rec_within_50_veh_h_or_10_perc))

                print("======= Output Distribution Weighted ==========")
                print("Weighted MAE: " + str(rec_mae_weighted))
                print("Weighted R^2: " + str(rec_r2_weighted))
                print("Weighted MAPE: " + str(rec_mape_weighted))
                print("Weighted % of non-zero samples within 10 percent error:" + str(rec_within_10_perc_weighted))
                print("Weighted % of samples within 50 veh/h error:" + str(rec_within_50_veh_h_weighted))
                print("Weighted % of samples within 50 veh/h or 10 percent error: " + str(
                    rec_within_50_veh_h_or_10_perc_weighted))

        if plots:

            assert buckets is not None, "Bucket data required for plotting!"

            plt.rcParams['figure.dpi'] = 300
            plt.rcParams['savefig.dpi'] = 300

            # Using MAE as main error function

            # we gather MAE for each graph
            plots_mae_individual = np.abs(true_outputs_prt_values - predicted_outputs_values)
            plots_mae_graph_level = []
            prev_index = 0
            for graph_idx in range(len(graph_sizes)):
                graph_mae = plots_mae_individual[prev_index:prev_index + graph_sizes[graph_idx]]
                plots_mae_graph_level.append(np.mean(graph_mae))
                prev_index += graph_sizes[graph_idx]

            # Terrors within graph size (scatter, x axis graph size, y axis error)
            plt.scatter(graph_sizes, plots_mae_graph_level, s=0.1, c="darkgreen")
            plt.xlabel('Graph Size')
            plt.ylabel('MAE')
            plt.title("Graph Size vs MAE")
            plt.show()

            if not skip_classification:
                # heatmap of confusion matrix
                cm = confusion_matrix(true_outputs_prt, predicted_outputs_prt)
                fig = plt.figure(dpi=500)
                ax = fig.add_subplot(111)
                cax = ax.matshow(cm, cmap="gray")
                plt.title('Confusion matrix')
                fig.colorbar(cax)
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.show()

                # binary heatmap of confusion matrix
                cm = confusion_matrix(true_outputs_prt, predicted_outputs_prt)
                cm[cm > 1] = 1
                fig = plt.figure(dpi=500)
                ax = fig.add_subplot(111)
                cax = ax.matshow(cm, cmap="gray")
                plt.title('Binary Confusion matrix (only 0 and >=1)')
                fig.colorbar(cax)
                plt.xlabel('Predicted')
                plt.ylabel('True')
                plt.show()

            # scatter plot predicted vs true
            plt.scatter(predicted_outputs_values, true_outputs_prt_values, s=0.1, c="black")
            plt.axline((0, 0), (3000, 3000))
            plt.xlabel('Predicted Output')
            plt.ylabel('True output')
            plt.title("Predicted vs True Output")
            plt.show()

            # scatter plot true vs predicted
            plt.scatter(true_outputs_prt_values, predicted_outputs_values, s=0.1, c="black")
            plt.axline((0, 0), (3000, 3000))
            plt.ylabel('Predicted Output')
            plt.xlabel('True output')
            plt.title("True Output vs Predicted")
            plt.show()

            # scatter plot predicted vs residual
            plt.scatter(predicted_outputs_values, true_outputs_prt_values - predicted_outputs_values,
                        s=0.1, c="black")
            plt.xlabel('Predicted Outputs')
            plt.ylabel('Residual')
            plt.title("Residual Plot")
            plt.show()

            # scatter plot predicted vs MAE
            plt.scatter(predicted_outputs_values, plots_mae_individual,
                        s=0.1, c="cornflowerblue")
            plt.xlabel('Predicted Outputs')
            plt.ylabel('Absolute Error')
            plt.title("Predicted Value vs Absolute Error")
            plt.show()

            # scatter plot MAE vs predicted (same data, but different perspective might help)
            plt.scatter(plots_mae_individual, predicted_outputs_values,
                        s=0.1, c="cornflowerblue")
            plt.ylabel('Predicted Outputs')
            plt.xlabel('Absolute Error')
            plt.title("Absolute Error vs Predicted Value")
            plt.show()

            # scatter plot true vs MAE
            plt.scatter(true_outputs_prt_values, plots_mae_individual,
                        s=0.1, c="darkblue")
            plt.xlabel('True Outputs')
            plt.ylabel('Absolute Error')
            plt.title("True Value vs Absolute Error")
            plt.show()

            # Histogram of AEs
            plt.hist(plots_mae_individual, bins=30)
            plt.xlabel('Absolute Error')
            plt.ylabel('Count')
            plt.title("Histogram of Absolute Error")
            plt.show()

            # ########################### Using WEIGHTED MAE as main error function ############################
            plots_mae_individual = np.abs(true_outputs_prt_values - predicted_outputs_prt_weighted)
            plots_mae_graph_level = []
            prev_index = 0
            for graph_idx in range(len(graph_sizes)):
                graph_mae = plots_mae_individual[prev_index:prev_index + graph_sizes[graph_idx]]
                plots_mae_graph_level.append(np.mean(graph_mae))
                prev_index += graph_sizes[graph_idx]

            # Terrors within graph size (scatter, x axis graph size, y axis error)
            plt.scatter(graph_sizes, plots_mae_graph_level, s=0.1, c="darkgreen")
            plt.xlabel('Graph Size')
            plt.ylabel('Weighted MAE')
            plt.title("Graph Size vs Weighted MAE")
            plt.show()

            # do linear regression here of graph sizes vs weighted MAE
            graph_sizes_sm = sm.add_constant(np.asarray(graph_sizes))
            plots_mae_graph_level = np.asarray(plots_mae_graph_level)
            model_g = sm.OLS(plots_mae_graph_level, graph_sizes_sm, missing='drop')
            results = model_g.fit()
            print("OLS for graph size as input and graph MAE as output")
            print(results.summary())

            # scatter plot predicted vs true
            plt.scatter(predicted_outputs_prt_weighted, true_outputs_prt_values, s=0.1, c="navy")
            plt.axline((0, 0), (3000, 3000))
            plt.xlabel('Weighted Predicted Output')
            plt.ylabel('True output')
            plt.title("Weighted Predicted vs True Output")
            plt.show()

            # scatter plot true vs predicted
            plt.scatter(true_outputs_prt_values, predicted_outputs_prt_weighted, s=0.1, c="navy")
            plt.axline((0, 0), (3000, 3000))
            plt.ylabel('Weighted Predicted Output')
            plt.xlabel('True output')
            plt.title("True Output vs Weighted Predicted")
            plt.show()

            # scatter plot predicted vs residual
            plt.scatter(predicted_outputs_prt_weighted, true_outputs_prt_values - predicted_outputs_prt_weighted,
                        s=0.1, c="navy")
            plt.xlabel('Predicted Outputs')
            plt.ylabel('Weighted Residual')
            plt.title("Weighted Residual Plot")
            plt.show()

            # scatter plot predicted vs MAE
            plt.scatter(predicted_outputs_prt_weighted, plots_mae_individual,
                        s=0.1, c="navy")
            plt.xlabel('Weighted Predicted Outputs')
            plt.ylabel('Absolute Error')
            plt.title("Weighted Predicted Value vs Absolute Error")
            plt.show()

            # scatter plot MAE vs predicted (same data, but different perspective might help)
            plt.scatter(plots_mae_individual, predicted_outputs_values,
                        s=0.1, c="navy")
            plt.ylabel('Weighted Predicted Outputs')
            plt.xlabel('Absolute Error')
            plt.title("Absolute Error vs Weighted Predicted Value")
            plt.show()

            # scatter plot true vs MAE
            plt.scatter(true_outputs_prt_values, plots_mae_individual,
                        s=0.1, c="darkblue")
            plt.xlabel('True Outputs')
            plt.ylabel('Weighted Absolute Error')
            plt.title("True Value vs Weighted Absolute Error")
            plt.show()

            # Histogram of AEs
            plt.hist(plots_mae_individual, bins=30)
            plt.xlabel('Weighted Absolute Error')
            plt.ylabel('Count')
            plt.title("Histogram of Weighted Absolute Error")
            plt.show()

        if skip_classification:
            rec_f1_prt = rec_mae_weighted
        else:
            # Record f1 and save model
            rec_f1_prt = f1_score(true_outputs_prt, predicted_outputs_prt, average='macro')

        model.train()

        if return_edge_details:
            return rec_f1_prt, predicted_outputs_values_weighted_detailed
        else:
            return rec_f1_prt

    def do_prt_f1_validation_score_direct_graph(self, validation_loader, model, device, verbose=True,
                                                visualizations=False, dataset_validation_extras=None, logger=None,
                                                bucket_to_ignore=None, buckets=None, plots=False,
                                                skip_classification=False, min_pred_value=None, y_scale=None,
                                                return_edge_details=False):
        return self._f1_validation_score_direct_graph(dimension=0, validation_loader=validation_loader, model=model,
                                                      visualizations=visualizations,
                                                      dataset_validation_extras=dataset_validation_extras,
                                                      logger=logger, device=device, verbose=verbose,
                                                      vis_edge_attr_weight="link_prt_volume",
                                                      bucket_to_ignore=bucket_to_ignore,
                                                      buckets=buckets, plots=plots,
                                                      skip_classification=skip_classification,
                                                      min_pred_value=min_pred_value,
                                                      y_scale=y_scale,
                                                      return_edge_details=return_edge_details)

    def do_put_f1_validation_score_direct_graph(self, validation_loader, model, device, verbose=True,
                                                visualizations=False, dataset_validation_extras=None, logger=None,
                                                bucket_to_ignore=None, buckets=None, plots=False,
                                                skip_classification=False, min_pred_value=None, y_scale=None,
                                                return_edge_details=False):
        return self._f1_validation_score_direct_graph(dimension=1, validation_loader=validation_loader, model=model,
                                                      visualizations=visualizations,
                                                      dataset_validation_extras=dataset_validation_extras,
                                                      logger=logger, device=device, verbose=verbose,
                                                      vis_edge_attr_weight="link_put_volume_without_walk",
                                                      bucket_to_ignore=bucket_to_ignore,
                                                      buckets=buckets, plots=plots,
                                                      skip_classification=skip_classification,
                                                      min_pred_value=min_pred_value,
                                                      y_scale=y_scale,
                                                      return_edge_details=return_edge_details)

    def _regr_mae_validation_score_direct_graph(self, dimension, validation_loader, model, device,
                                                output_scaling, log_preprocess=True, mask_below_val=0.0,
                                                verbose=True, visualizations=False, dataset_validation_extras=None,
                                                logger=None, vis_edge_attr_weight="link_prt_volume",
                                                plot_scatter_pred=False):
        """
        NOTE: THIS IS FOR LINEGRAPH CONVERSION om a regression setting and returns MAE!
        Evaluates a model on the given validation set, looking online at the PrT results (index 0).

        :param validation_loader: loader instance with validation data, contains both PrT (index 0), and PuT (index 1).
        :param model: Assumes that PrT is output
        :param device: Pytorch device instance
        :param output_scaling: The scaling factor to apply to outputs.
        :param log_preprocess: Whether a log preprocess was used. If set to true, values will be exponentiated before
        error calculation. This ensures that the error values are in veh/h units.
        :param mask_below_val: All target values below this value will be masked out as well. Value should be in veh/h.
        :param verbose: True for more information
        :param visualizations: Set to true to visualize after each example.
        :param dataset_validation_extras: List of dictionaries with extra information, used for visualizations
        :param logger: experiment_logger instance.
        :param plot_scatter_pred: If set to true, will plot the output vs true labels
        :return: Returns final MAE score.
        """

        predicted_outputs_prt = []
        true_outputs_prt = []

        post_processing = DataPostProcessorPyTorchGeo()

        model.eval()

        # First PrT
        with torch.no_grad():
            for idx, data in zip(range(len(validation_loader)), validation_loader):
                # Do prediction on validation set
                pred = model(data.to(device))

                pred = pred.cpu()
                data = data.cpu()
                y = data.y[:, dimension]

                data.mask = data.mask.to(torch.bool)

                # Apply post processing
                pred_masked = pred[data.mask]
                y_masked = y[data.mask]

                if log_preprocess:
                    pred_masked = np.exp(pred_masked) - 1.0
                    y_masked = np.exp(y_masked) - 1.0

                pred_masked = pred_masked * output_scaling
                y_masked = y_masked * output_scaling

                if visualizations:
                    pred_output_vis = pred_masked.numpy().copy()

                # Mask low values out
                y_low_mask = y_masked >= mask_below_val
                y_masked = y_masked[y_low_mask]
                pred_masked = pred_masked[y_low_mask]

                predicted_outputs_prt.append(pred_masked)
                true_outputs_prt.append(y_masked)

                # Do visualizations
                if visualizations:

                    # Do post processing viz
                    data_extras = dataset_validation_extras[idx]
                    pred_np = pred.numpy().astype(float)

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        pred_np,
                        "predicted_output")

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        data.mask,
                        "mask")

                    # add to original
                    original_edges = []
                    for node_idx in range(pred_np.shape[0]):
                        if node_idx in data_extras["original_nodes_to_edges"]:
                            u, v = data_extras["original_nodes_to_edges"][node_idx]
                            original_edges.append((u, v))

                    data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(
                        data_extras["networkx_original"],
                        original_edges,
                        np.squeeze(pred_output_vis),
                        "predicted_output")

                    post_processing.visualize_graph_pyvis(data_extras["networkx_obj"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="predicted_output",
                                                          heading="Validation Set - Prediction on Line Graph")

                    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="is_zone",
                                                          edge_attribute_weight="predicted_output",
                                                          heading="Validation Set - Prediction on True Graph",
                                                          edge_weight_coefficient=1.0/200,
                                                          edge_colour_coefficient=1.0/200)

                    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="is_zone",
                                                          edge_attribute_weight=vis_edge_attr_weight,
                                                          heading="Validation Set - Targets on True Graph",
                                                          edge_weight_coefficient=1.0 / 200,
                                                          edge_colour_coefficient=1.0 / 200)

        # Calculate scores PrT
        true_outputs_prt = np.concatenate(true_outputs_prt, axis=0)
        predicted_outputs_prt = np.concatenate(predicted_outputs_prt, axis=0)

        # Record MAE
        rec_mae = mean_absolute_error(true_outputs_prt, predicted_outputs_prt)
        rec_mse = mean_squared_error(true_outputs_prt, predicted_outputs_prt, squared=True)
        rec_rmse = mean_squared_error(true_outputs_prt, predicted_outputs_prt, squared=False)
        rec_r2 = r2_score(true_outputs_prt, predicted_outputs_prt)
        rec_mape = mean_absolute_percentage_error(true_outputs_prt, predicted_outputs_prt, )

        if plot_scatter_pred:

            # First predicted vs true output
            plt.scatter(predicted_outputs_prt, true_outputs_prt, s=0.1, c="black")
            plt.axline((0, 0), (3000, 3000))
            plt.xlabel('Predicted Output')
            plt.ylabel('True output')
            plt.title("Predicted vs True Output")
            plt.show()

            # Next residual plot
            plt.scatter(predicted_outputs_prt, true_outputs_prt - np.squeeze(predicted_outputs_prt), s=0.1, c="black")
            plt.xlabel('Predicted Outputs')
            plt.ylabel('Residual')
            plt.title("Residual Plot")
            plt.show()

        if verbose:
            # print out MAE, MSE, RMSE, R2

            print("True outputs")
            ExperimentLogger.print_histogram(true_outputs_prt)

            print("Predicted outputs")
            ExperimentLogger.print_histogram(predicted_outputs_prt)

            print("MAE: " + str(rec_mae))
            print("MSE: " + str(rec_mse))
            print("RMSE: " + str(rec_rmse))
            print("R^2: " + str(rec_r2))
            print("MAPE: " + str(rec_mape))

        model.train()

        return float(rec_mae)

    def do_regr_mae_prt_validation_score_direct_graph(self, validation_loader, model, device, output_scaling,
                                                      verbose=True, log_preprocess=True, mask_below_val=0.0,
                                                      visualizations=False, dataset_validation_extras=None, logger=None,
                                                      plot_scatter_pred=False):
        return self._regr_mae_validation_score_direct_graph(dimension=0, validation_loader=validation_loader,
                                                            model=model,
                                                            visualizations=visualizations,
                                                            dataset_validation_extras=dataset_validation_extras,
                                                            logger=logger, device=device, verbose=verbose,
                                                            vis_edge_attr_weight="link_prt_volume",
                                                            output_scaling=output_scaling,
                                                            log_preprocess=log_preprocess,
                                                            mask_below_val=mask_below_val,
                                                            plot_scatter_pred=plot_scatter_pred)

    def do_regr_mae_put_validation_score_direct_graph(self, validation_loader, model, device, output_scaling,
                                                      verbose=True, log_preprocess=True, mask_below_val=0.0,
                                                      visualizations=False, dataset_validation_extras=None, logger=None,
                                                      plot_scatter_pred=False):
        return self._regr_mae_validation_score_direct_graph(dimension=1, validation_loader=validation_loader,
                                                            model=model,
                                                            visualizations=visualizations,
                                                            dataset_validation_extras=dataset_validation_extras,
                                                            logger=logger, device=device, verbose=verbose,
                                                            vis_edge_attr_weight="link_put_volume_without_walk",
                                                            output_scaling=output_scaling,
                                                            log_preprocess=log_preprocess,
                                                            mask_below_val=mask_below_val,
                                                            plot_scatter_pred=plot_scatter_pred)

    def _hierarchical_regr_mae_validation_score_direct_graph(self, validation_loader, model, device, buckets,
                                                            mask_below_val=0.0,
                                                            verbose=True, visualizations=False, dataset_validation_extras=None,
                                                            logger=None, vis_edge_attr_weight="link_prt_volume",
                                                            plot_scatter_pred=False, eval_mode=True):
        """
        NOTE: THIS IS FOR LINEGRAPH CONVERSION om a regression setting and returns MAE!
        Evaluates a model on the given validation set, looking online at the PrT results (index 0).

        :param validation_loader: loader instance with validation data, contains both PrT (index 0), and PuT (index 1).
        :param model: Assumes that PrT is output
        :param device: Pytorch device instance
        :param buckets: Buckets for the classification values
        :param log_preprocess: Whether a log preprocess was used. If set to true, values will be exponentiated before
        error calculation. This ensures that the error values are in veh/h units.
        :param mask_below_val: All target values below this value will be masked out as well. Value should be in veh/h.
        :param verbose: True for more information
        :param visualizations: Set to true to visualize after each example.
        :param dataset_validation_extras: List of dictionaries with extra information, used for visualizations
        :param logger: experiment_logger instance.
        :param plot_scatter_pred: If set to true, will plot the output vs true labels
        :param eval_mode: If set to false, will evaluate in training mode, i.e. regression using true values
        :return: Returns final MAE score.
        """

        predicted_outputs_prt_class = []
        true_outputs_prt_class = []
        predicted_outputs_prt_regr = []
        true_outputs_prt_regr = []

        post_processing = DataPostProcessorPyTorchGeo()

        if eval_mode:
            model.eval()
        else:
            print("Warning: evaluating in training mode!")
            model.train()

        def convert_array_to_real_values(classification, regression):
            true_val = []
            classification = classification.to(torch.long)
            for idx in range(regression.shape[0]):
                high_val = buckets[classification[idx]]
                low_val = 0 if classification[idx] == 0 else buckets[classification[idx] - 1]
                val = np.squeeze(regression[idx].cpu().item())
                new_val = (((val + 1) * 0.5) * (high_val - low_val)) + low_val
                true_val.append(new_val)
            true_val = np.asarray(true_val)
            return true_val

        # First PrT
        with torch.no_grad():
            for idx, data in zip(range(len(validation_loader)), validation_loader):
                # Do prediction on validation set
                pred_class, pred_regr = model(data.to(device))

                _, pred_class = pred_class.cpu().max(dim=1)
                data = data.cpu()
                y = data.y

                data.mask = data.mask.to(torch.bool)

                # Apply post processing
                pred_class_masked = pred_class[data.mask]
                pred_regr_masked = pred_regr[data.mask]
                y_masked = y[data.mask, :]

                if eval_mode is False:
                    pred_class_masked = y_masked[:, 0]

                # process output and true targets to correct format
                pred_true_val = convert_array_to_real_values(pred_class_masked, pred_regr_masked)

                y_masked_class = y_masked[:, 0]
                y_true_val = convert_array_to_real_values(y_masked_class, y_masked[:, 1])

                if visualizations:
                    pred_output_vis = pred_true_val.copy()

                # Mask low values out
                y_low_mask = y_true_val >= mask_below_val

                pred_class_masked = pred_class_masked[y_low_mask]
                pred_true_val_masked = pred_true_val[y_low_mask]

                y_masked_class = y_masked_class[y_low_mask]
                y_masked_regr = y_true_val[y_low_mask]

                # note down classification results as well
                predicted_outputs_prt_class.append(pred_class_masked)
                predicted_outputs_prt_regr.append(pred_true_val_masked)

                true_outputs_prt_class.append(y_masked_class)
                true_outputs_prt_regr.append(y_masked_regr)

                # Do visualizations
                if visualizations:

                    # TODO: test out viz

                    # Do post processing viz
                    data_extras = dataset_validation_extras[idx]
                    pred_np = pred_regr.numpy().astype(float)   # TODO: check this

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        pred_np,
                        "predicted_output")

                    data_extras["networkx_obj"] = post_processing.apply_values_to_networkx_nodes(
                        data_extras["networkx_obj"],
                        data_extras["node_order"],
                        data.mask,
                        "mask")

                    # add to original
                    original_edges = []
                    for node_idx in range(pred_np.shape[0]):
                        if node_idx in data_extras["original_nodes_to_edges"]:
                            u, v = data_extras["original_nodes_to_edges"][node_idx]
                            original_edges.append((u, v))

                    data_extras["networkx_original"] = post_processing.apply_values_to_networkx_edges(
                        data_extras["networkx_original"],
                        original_edges,
                        np.squeeze(pred_output_vis),
                        "predicted_output")

                    post_processing.visualize_graph_pyvis(data_extras["networkx_obj"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="predicted_output",
                                                          heading="Validation Set - Prediction on Line Graph")

                    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="is_zone",
                                                          edge_attribute_weight="predicted_output",
                                                          heading="Validation Set - Prediction on True Graph",
                                                          edge_weight_coefficient=1.0/200,
                                                          edge_colour_coefficient=1.0/200)

                    post_processing.visualize_graph_pyvis(data_extras["networkx_original"], logger.visualization_path(),
                                                          node_attribute_to_be_label="is_zone",
                                                          node_attribute_to_be_group="is_zone",
                                                          edge_attribute_weight=vis_edge_attr_weight,
                                                          heading="Validation Set - Targets on True Graph",
                                                          edge_weight_coefficient=1.0 / 200,
                                                          edge_colour_coefficient=1.0 / 200)

        def within_n_percent_error(true, prediction, n=0.1):
            mask = true > 1.0   # Only select those which aren't small values, as they perturbate the output
            true = true[mask]
            prediction = prediction[mask]
            difference = np.abs(true - prediction)
            error = difference / true
            error_within_n = np.sum(error < n)
            total_num = error.shape[0]
            return error_within_n/total_num

        # Calculate scores PrT
        true_outputs_prt_regr = np.concatenate(true_outputs_prt_regr, axis=0)
        predicted_outputs_prt_regr = np.concatenate(predicted_outputs_prt_regr, axis=0)

        # Record MAE
        rec_mae = mean_absolute_error(true_outputs_prt_regr, predicted_outputs_prt_regr)
        rec_mse = mean_squared_error(true_outputs_prt_regr, predicted_outputs_prt_regr, squared=True)
        rec_rmse = mean_squared_error(true_outputs_prt_regr, predicted_outputs_prt_regr, squared=False)
        rec_r2 = r2_score(true_outputs_prt_regr, predicted_outputs_prt_regr)
        rec_mape = mean_absolute_percentage_error(true_outputs_prt_regr, predicted_outputs_prt_regr)
        rec_within_10_perc = within_n_percent_error(true_outputs_prt_regr, predicted_outputs_prt_regr, n=0.1)

        # calculate classification statistics as well
        true_outputs_prt_class = np.concatenate(true_outputs_prt_class, axis=0)
        predicted_outputs_prt_class = np.concatenate(predicted_outputs_prt_class, axis=0)

        rec_f1_prt = f1_score(true_outputs_prt_class, predicted_outputs_prt_class, average='macro')

        if plot_scatter_pred:

            # First predicted vs true output
            plt.scatter(predicted_outputs_prt_regr, true_outputs_prt_regr, s=0.1, c="black")
            plt.axline((0, 0), (3000, 3000))
            plt.xlabel('Predicted Output')
            plt.ylabel('True output')
            plt.title("Predicted vs True Output")
            plt.show()

            # Next residual plot
            plt.scatter(predicted_outputs_prt_regr, true_outputs_prt_regr - np.squeeze(predicted_outputs_prt_regr),
                        s=0.1, c="black")
            plt.xlabel('Predicted Outputs')
            plt.ylabel('Residual')
            plt.title("Residual Plot")
            plt.show()

        if verbose:
            # print out MAE, MSE, RMSE, R2

            print("True outputs")
            ExperimentLogger.print_histogram(true_outputs_prt_regr)

            print("Predicted outputs")
            ExperimentLogger.print_histogram(predicted_outputs_prt_regr)

            print("MAE: " + str(rec_mae))
            print("MSE: " + str(rec_mse))
            print("RMSE: " + str(rec_rmse))
            print("R^2: " + str(rec_r2))
            print("MAPE: " + str(rec_mape))
            print("% of non-zero samples within 10 percent error:" + str(rec_within_10_perc))

            # print classification statistics as well
            print("Confusion Matrix:")
            print(confusion_matrix(true_outputs_prt_class, predicted_outputs_prt_class))

            print("Validation scores PrT:")
            print(classification_report(true_outputs_prt_class, predicted_outputs_prt_class))

        model.train()

        return float(rec_mae)

    def do_hierarchical_regr_mae_prt_validation_score_direct_graph(self, validation_loader, model, device,
                                                                   buckets,
                                                                   verbose=True, log_preprocess=True,
                                                                   mask_below_val=0.0,
                                                                   visualizations=False, dataset_validation_extras=None,
                                                                   logger=None,
                                                                   plot_scatter_pred=False, eval_mode=True):
        return self._hierarchical_regr_mae_validation_score_direct_graph(validation_loader=validation_loader,
                                                                        model=model,
                                                                        visualizations=visualizations,
                                                                        dataset_validation_extras=dataset_validation_extras,
                                                                        logger=logger, device=device, verbose=verbose,
                                                                        vis_edge_attr_weight="link_prt_volume",
                                                                        buckets=buckets,
                                                                        mask_below_val=mask_below_val,
                                                                        plot_scatter_pred=plot_scatter_pred,
                                                                         eval_mode= eval_mode)



import time

import numpy as np
import itertools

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
                                          vis_edge_attr_weight="link_prt_volume"):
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
        :return: Returns final macro F1 score.
        """

        predicted_outputs_prt = []
        true_outputs_prt = []

        post_processing = DataPostProcessorPyTorchGeo()

        model.eval()

        # First PrT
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
                pred_masked = pred[data.mask]
                y_masked = y[data.mask]

                predicted_outputs_prt.append(pred_masked)
                true_outputs_prt.append(y_masked)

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

        if verbose:
            print("Confusion Matrix:")
            print(confusion_matrix(true_outputs_prt, predicted_outputs_prt))

            print("Validation scores PrT:")
            print(classification_report(true_outputs_prt, predicted_outputs_prt))

        # Record f1 and save model
        rec_f1_prt = f1_score(true_outputs_prt, predicted_outputs_prt, average='macro')

        model.train()

        return rec_f1_prt

    def do_prt_f1_validation_score_direct_graph(self, validation_loader, model, device, verbose=True,
                                                visualizations=False, dataset_validation_extras=None, logger=None):
        return self._f1_validation_score_direct_graph(dimension=0, validation_loader=validation_loader, model=model,
                                                      visualizations=visualizations,
                                                      dataset_validation_extras=dataset_validation_extras,
                                                      logger=logger, device=device, verbose=verbose,
                                                      vis_edge_attr_weight="link_prt_volume")

    def do_put_f1_validation_score_direct_graph(self, validation_loader, model, device, verbose=True,
                                                visualizations=False, dataset_validation_extras=None, logger=None):
        return self._f1_validation_score_direct_graph(dimension=1, validation_loader=validation_loader, model=model,
                                                      visualizations=visualizations,
                                                      dataset_validation_extras=dataset_validation_extras,
                                                      logger=logger, device=device, verbose=verbose,
                                                      vis_edge_attr_weight="link_put_volume_without_walk")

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

    def _hierarchical_regr_mae_validation_score_direct_graph(self, dimension, validation_loader, model, device,
                                                            output_scaling, mask_below_val=0.0,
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

                # TODO: process output and true targets to correct format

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

                # TODO: note down classification results as well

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

        # TODO: calculate classification statistics as well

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

            # TODO: print classification statistics as well

        model.train()

        return float(rec_mae)



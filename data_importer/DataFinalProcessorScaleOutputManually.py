import numpy as np
from data_importer.DataFinalProcessorBase import DataFinalProcessorBase
from experiments.experiment_logger import ExperimentLogger


class DataFinalProcessorScaleOutputManually(DataFinalProcessorBase):
    """
    Scales output by multiplying by scaling factor
    """

    def __init__(self, dim_to_scale, scaling_factor, log=False):
        self.dim_to_scale = dim_to_scale
        self.min = None
        self.max = None
        self.scaling_factor = scaling_factor
        self.log = log

    def __call__(self, data_in):
        """
        Normalizes provided output dimension to be between 0 and 1.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple ofTrue
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        print("DataFinalProcessorScaleOutputManually: Scaling outputs")

        data_in_n = [x[3] for x in data_in]

        data_out_o = []
        masks = []
        for x, idx in zip(data_in_n, range(len(data_in_n))):

            # Do scaling
            x[:, self.dim_to_scale] = x[:, self.dim_to_scale] * self.scaling_factor

            if self.log:
                x[:, self.dim_to_scale] = np.log(x[:, self.dim_to_scale] + 1.0)

            data_out_o.append(x)

            # Calculate mask for later debugging
            node_originals_idx = data_in[idx][4]["node_originals_index"]
            mask = np.ones(shape=(x.shape[0],))
            mask[node_originals_idx] = 0
            masks.append(mask.astype(bool))

        data_out = [(data_in[idx][0], data_in[idx][1], data_in[idx][2], data_out_o[idx], data_in[idx][4])
                    for idx in range(len(data_in))]

        # print out info
        print("Scaling factor used: " + str(self.scaling_factor))

        print("Histogram of values post processed")

        data_flat = np.concatenate(data_in_n, axis=0)[:, self.dim_to_scale]
        masks = np.concatenate(masks, axis=0)
        ExperimentLogger.print_histogram(data_flat[masks])

        return data_out










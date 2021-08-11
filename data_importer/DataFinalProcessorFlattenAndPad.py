import numpy as np
from data_importer.DataFinalProcessorBase import DataFinalProcessorBase
import progressbar
import numpy


class DataFinalProcessorFlattenAndPad(DataFinalProcessorBase):

    def __call__(self, data_in):
        """
        Flattens input, adjacency matrix and output. Additionally, adds padding so that they're equal to the largest
        entry.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of networks, each entry a tuple of
        (index, (adjacency_matrix, mask), input_feature_matrix, output_feature_matrix, extras_dic), with mask being ones for valid
        nodes and 0 for invalid.
        """

        print("DataFinalProcessorFlattenAndPad starting")

        max_adj_size = max([x[1].shape[0] for x in data_in])
        feature_size = max([x[2].shape[1] for x in data_in])
        output_size = max([x[3].shape[1] for x in data_in])

        target_adj_shape = (max_adj_size, max_adj_size)
        target_input_shape = (max_adj_size, feature_size)
        target_output_shape = (max_adj_size, output_size)

        data_out = []
        adj_out = None
        inpu_out = None
        outp_out = None

        for index, adj, inpu, outp, extras_dic in progressbar.progressbar(data_in):

            # first add padding
            pad_adj = np.subtract(target_adj_shape, adj.shape)
            pad_inp = np.subtract(target_input_shape, inpu.shape)
            pad_out = np.subtract(target_output_shape, outp.shape)

            adj_out = np.pad(adj, ((0, pad_adj[0]), (0, pad_adj[1])), 'constant', constant_values=0)
            inpu_out = np.pad(inpu, ((0, pad_inp[0]), (0, pad_inp[1])), 'constant', constant_values=0)
            outp_out = np.pad(outp, ((0, pad_out[0]), (0, pad_out[1])), 'constant', constant_values=0)

            # Add mask for output
            out_mask_out = np.ones(outp.shape)
            out_mask_out = np.pad(out_mask_out, ((0, pad_out[0]), (0, pad_out[1])), 'constant', constant_values=0)

            # then flatten
            adj_out = adj_out.flatten()
            inpu_out = inpu_out.flatten()
            outp_out = outp_out.flatten()
            out_mask_out = out_mask_out.flatten()

            assert outp_out.shape == out_mask_out.shape, "DataFinalProcessorFlattenAndPad: wrong output and mask shapes"

            data_out.append((index, adj_out, inpu_out, (outp_out, out_mask_out), extras_dic))

        print("Output shapes - Adj shape: " + str(adj_out.shape) + " input shape: " + str(inpu_out.shape) +
              " output shape: " + str(outp_out.shape))

        return data_out



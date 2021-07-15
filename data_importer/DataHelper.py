import numpy as np
import progressbar


class DataHelper:

    def merge_adj_and_input(self, data_in):
        """
        Merges previously flattened adjacency and input vectors.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix_flattened, input_feature_matrix_flattened, output_feature_matrix)

        :return: List of networks, each entry a tuple of
        (index, adj_and_input_merged, output_feature_matrix)
        """

        data_out = []

        for index, adj, inp, out in progressbar.progressbar(data_in):

            new_in = np.concatenate([adj, inp], axis=0)

            data_out.append((index, new_in, out))

        return data_out

    def split_adj_inp_out(self, data_in):
        """
        Splits into individual

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)

        :return: [adjacency_matrix], [input_feature_matrix], [output_feature_matrix]
        """

        adj_out = [x[1] for x in data_in]
        inp_out = [x[2] for x in data_in]
        out_out = [x[3] for x in data_in]

        return adj_out, inp_out, out_out

    def split_inp_out(self, data_in):
        """
        Splits into individual

        :param data_in: List of networks, each entry a tuple of
        (index, adj_and_input_merged, output_feature_matrix)

        :return: [adj_and_input_merged], [output_feature_matrix]
        """

        inp_out = [x[1] for x in data_in]
        out_out = [x[2] for x in data_in]

        return inp_out, out_out







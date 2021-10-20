import numpy as np
import progressbar


class DataHelper:

    def merge_adj_and_input(self, data_in):
        """
        Merges previously flattened adjacency and input vectors.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix_flattened, input_feature_matrix_flattened, (output_feature_flat, output_feature_mask), extras_dic)

        :return: List of networks, each entry a tuple of
        (index, adj_and_input_merged, output_feature_matrix, output_feature_mask)
        """

        data_out = []

        for index, adj, inp, out, extras_dic in progressbar.progressbar(data_in):

            out_val, out_mask = out

            new_in = np.concatenate([adj, inp], axis=0)

            data_out.append((index, new_in, out_val, out_mask))

        return data_out

    def split_adj_inp_out(self, data_in):
        """
        Splits into individual

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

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
        (index, adj_and_input_merged, output_feature_flat, output_feature_mask, extras_dic)

        :return: [adj_and_input_merged], [output_feature_flat], [output_mask]
        """

        inp_out = [x[1] for x in data_in]
        out_out = [x[2] for x in data_in]
        out_mask = [x[3] for x in data_in]

        return inp_out, out_out, out_mask

    def convert_to_pytorch_geo(self, data_in):
        """
        Converts given dataset to pytroch geo Data list.

        param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)

        :return: List of pytroch data objects
        """
        from torch_geometric.data import Data
        import scipy.sparse
        import torch_geometric.utils
        import torch

        print("Data Helper: Converting to PyTorch Geo objects")
        output_list = []

        for idx in progressbar.progressbar(range(len(data_in))):
            # convert adj matrix to sparse matrices
            sparse_adj_matrix = scipy.sparse.coo_matrix(data_in[idx][1])

            # convert sparse matrix to edge list
            edge_index, edge_weight = torch_geometric.utils.from_scipy_sparse_matrix(sparse_adj_matrix)

            # reate new data object with appriate values
            new_data_obj = Data(x=torch.from_numpy(data_in[idx][2]).to(torch.float32), edge_index=edge_index,
                                edge_weight=edge_weight,
                                y=torch.from_numpy(data_in[idx][3]).to(torch.long))

            # add data object to output list
            output_list.append(new_data_obj)

        # Add extras to output list as well
        output_list_extras = [x[4] for x in data_in]

        return output_list, output_list_extras

    def split_nodes(self, data_in):
        """
        Splits the input into a long list of node feature and target value. I.e. each node without graph info.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix_flattened, input_feature_matrix_flattened, (output_feature_flat, output_feature_mask), extras_dic)
        :return: [input_list], [output_list]
        """

        print("DataHelper: splitting nodes")
        data_out_inp = []
        data_out_out = []

        for index, adj, inp, out, extras_dic in progressbar.progressbar(data_in):
            for idx in range(inp.shape[0]):
                data_out_inp.append(inp[idx, :])
                data_out_out.append(out[idx, :])

        return data_out_inp, data_out_out

    def split_nodes_orginal_edges(self, data_in):
        """
        Splits the input into a long list of node feature and target value. I.e. each node without graph info.
        Only takes the nodes which were originally edges

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix_flattened, input_feature_matrix_flattened, (output_feature_flat, output_feature_mask), extras_dic)
        :return: [input_list], [output_list]
        """

        print("DataHelper: splitting nodes")
        data_out_inp = []
        data_out_out = []

        # need to take only the nodes to classify

        for index, adj, inp, out, extras_dic in progressbar.progressbar(data_in):

            nodes_to_extract = list(extras_dic["original_nodes_to_edges"].keys())

            for idx in range(inp.shape[0]):
                if idx in nodes_to_extract:
                    data_out_inp.append(inp[idx, :])
                    data_out_out.append(out[idx, :])

        return data_out_inp, data_out_out

    def convert_to_pytorch_geo_node_mask(self, data_in, classification=True, zone_adj_matrix=True):
        """
        Converts given dataset to pytroch geo Data list.

        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        :param classification: Whether it is classification setting or not. For classification converts output to long,
        else to float32
        :param zone_adj_matrix: If set to True, then will also add in zone adj matrix into pytorch object.

        :return: List of pytroch data objects
        """
        from torch_geometric.data import Data
        import scipy.sparse
        import torch_geometric.utils
        import torch

        print("Data Helper: Converting to PyTorch Geo objects")
        output_list = []

        for idx in progressbar.progressbar(range(len(data_in))):

            # convert adj matrix to sparse matrices
            sparse_adj_matrix = scipy.sparse.coo_matrix(data_in[idx][1])

            # convert sparse matrix to edge list
            edge_index, edge_weight = torch_geometric.utils.from_scipy_sparse_matrix(sparse_adj_matrix)

            # create new data object with appriate values
            y_type = torch.long if classification else torch.float32

            new_data_obj = Data(x=torch.from_numpy(data_in[idx][2]).to(torch.float32), edge_index=edge_index,
                                edge_weight=edge_weight,
                                y=torch.from_numpy(data_in[idx][3]).to(y_type))

            # Create mask from extras object
            node_originals_idx = data_in[idx][4]["node_originals_index"]
            mask = np.ones(shape=(new_data_obj.num_nodes,))
            mask[node_originals_idx] = 0
            mask = torch.from_numpy(mask).to(torch.float32)
            new_data_obj.mask = mask

            # add data object to output list
            output_list.append(new_data_obj)

            # add zone adjacency matrix
            if zone_adj_matrix:
                zone_edge_index, zone_edge_weight = torch_geometric.utils.from_scipy_sparse_matrix(
                    data_in[idx][4]["zone_adjacency_matrix"])
                new_data_obj.zone_edge_index = zone_edge_index.to(torch.int64)
                new_data_obj.zone_edge_weight = zone_edge_weight.to(torch.float32)

        # Add extras to output list as well
        output_list_extras = [x[4] for x in data_in]

        return output_list, output_list_extras

import numpy as np
from sklearn.model_selection import train_test_split
import progressbar


class DataSplitter:
    """
    Splits data into training, validation and test. Stratified on graph size.
    """

    def __init__(self, training_split, validation_split, test_split, seed):

        assert training_split + validation_split + test_split == 1, "DataSplitter: Split does not add up to 1"

        self.training_split = training_split
        self.validation_split = validation_split
        self.test_split = test_split
        self.seed = seed

    def __call__(self, data_in):
        """
        Process data
        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        :return: training_data, validation_data, test_data - each *_data is a tuple of:
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix)
        """

        print("Splitting Dataset")

        data_indices = [x[0] for x in data_in]
        graph_sizes = np.asarray([x[1].shape[0] for x in data_in])

        # Post processing graph sizes to group into new buckets of size >= 3
        unique, counts = np.unique(graph_sizes, return_counts=True)
        groups_too_small = unique[counts < 3]
        groups_fine = unique[np.where(counts >= 3)[0]]
        for group_idx in range(groups_too_small.shape[0]):
            old_group = groups_too_small[group_idx]
            new_group = groups_fine[np.argmin(np.abs(groups_fine - old_group))]
            graph_sizes[graph_sizes == old_group] = new_group

        # TODO: split data and stratify on graph size
        train_valid_indices, test_indices = train_test_split(data_indices, test_size=self.test_split,
                                                             random_state=self.seed, stratify=graph_sizes,
                                                             shuffle=True)

        # TODO: optimize this!
        graph_sizes_train_valid = []
        data_indices = np.asarray(data_indices)

        for i in progressbar.progressbar(train_valid_indices):
            og_index = np.where(data_indices == i)[0][0]
            graph_sizes_train_valid.append(graph_sizes[og_index])  # TODO: use graph sizes from above

        train_indices, valid_indices = train_test_split(train_valid_indices, test_size=self.test_split,
                                                        random_state=self.seed, stratify=graph_sizes_train_valid,
                                                        shuffle=True)

        #  TODO: select correct samples based on indices

        dataset_train = []
        dataset_validation = []
        dataset_test = []

        for index, adj, inpu, out in progressbar.progressbar(data_in):

            if index in train_indices:
                dataset_train.append((index, adj, inpu, out))
            elif index in valid_indices:
                dataset_validation.append((index, adj, inpu, out))
            elif index in test_indices:
                dataset_test.append((index, adj, inpu, out))
            else:
                raise Exception("DataSplitter: index not in any split: " + str(index))


        # TODO: shuffle individual datasets?
        # TODO: clean up

        # TODO: test if it works

        return dataset_train, dataset_validation, dataset_test

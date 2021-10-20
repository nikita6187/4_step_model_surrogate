import numpy as np
from sklearn.model_selection import train_test_split
import progressbar
import random


class DataSplitter:
    """
    Splits data into training, validation and test. Stratified on graph size.
    """

    def __init__(self, training_split, validation_split, test_split, debug_output=False):

        assert training_split + validation_split + test_split == 1, "DataSplitter: Split does not add up to 1"

        self.training_split = training_split
        self.validation_split = validation_split
        self.test_split = test_split
        self.debug_output = debug_output

        self.seed = 42   # DO NOT CHANGE THIS
        random.seed(self.seed)
        np.random.seed(self.seed)

    def __call__(self, data_in, indices_check=None):
        """
        Process data
        :param data_in: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        :param indices_check: Tuple of three lists [train_indices, valid_indices, test_indices]. If none, then generates
        them. Should only be done once, as cache manager then makes sure that indices stay the same.
        :return: training_data, validation_data, test_data, valid_indices - each *_data is a tuple of:
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix, extras_dic)
        """

        print("Splitting Dataset")

        # TODO: add functionality for multi-indices and using previous validation dataset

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

        # Split train+validation and test set
        if indices_check is None:
            # In case no external indices provided
            train_valid_indices, test_indices = train_test_split(data_indices, test_size=self.test_split,
                                                                 random_state=self.seed, stratify=graph_sizes,
                                                                 shuffle=True)

            # Preprocess train/valid set graph sizes
            graph_sizes_train_valid = []
            data_indices = np.asarray(data_indices)

            for i in progressbar.progressbar(train_valid_indices):
                og_index = np.where(data_indices == i)[0][0]
                graph_sizes_train_valid.append(graph_sizes[og_index])

            # Split train/validation
            train_indices, valid_indices = train_test_split(train_valid_indices, test_size=self.test_split,
                                                            random_state=self.seed, stratify=graph_sizes_train_valid,
                                                            shuffle=True)
        else:
            # In case we have well defined all indices
            train_indices, valid_indices, test_indices = indices_check
            assert set(train_indices).intersection(set(valid_indices)) == set(), \
                "Data Splitter: Train and validation indices set overlap!"
            assert set(valid_indices).intersection(set(test_indices)) == set(), \
                "Data Splitter: Test and validation indices set overlap!"
            assert set(train_indices).intersection(set(test_indices)) == set(), \
                "Data Splitter: Train and test set indices overlap!"

        # Select correct samples based on indices
        dataset_train = []
        dataset_validation = []
        dataset_test = []

        for index, adj, inpu, out, extras_dic in progressbar.progressbar(data_in):

            if index in train_indices:
                dataset_train.append((index, adj, inpu, out, extras_dic))
            elif index in valid_indices:
                dataset_validation.append((index, adj, inpu, out, extras_dic))
            elif index in test_indices:
                dataset_test.append((index, adj, inpu, out, extras_dic))
            else:
                raise Exception("DataSplitter: index not in any split: " + str(index))

        # shuffle individual datasets
        random.shuffle(dataset_train)

        # Do not shuffle other sets as they are to be used only for eval
        # random.shuffle(dataset_validation)
        # random.shuffle(dataset_test)

        # Extra debugs
        if self.debug_output:

            # Compare histograms, should be similar
            import matplotlib.pyplot as plt
            plt.hist([x[1].shape[0] for x in data_in])
            plt.show()
            plt.hist([x[1].shape[0] for x in dataset_train])
            plt.show()
            plt.hist([x[1].shape[0] for x in dataset_validation])
            plt.show()
            plt.hist([x[1].shape[0] for x in dataset_test])
            plt.show()

        # Do automatic testing for overlaps
        d1 = [x[0] for x in dataset_train]
        d2 = [x[0] for x in dataset_validation]
        d3 = [x[0] for x in dataset_test]
        d4 = [x[0] for x in data_in]

        assert set(d1).intersection(set(d2)) == set(), "Data Splitter: Train and validation set overlap!"
        assert set(d2).intersection(set(d3)) == set(), "Data Splitter: Test and validation set overlap!"
        assert set(d1).intersection(set(d3)) == set(), "Data Splitter: Train and test set overlap!"
        assert set(d1).union(set(d2)).union(set(d3)) == set(d4), "Data Splitter: Sets do not add up to full dataset!"

        # Do Prints
        print("Size of train dataset: " + str(len(dataset_train)))
        print("Size of validation dataset: " + str(len(dataset_validation)))
        print("Size of test dataset: " + str(len(dataset_test)))

        return dataset_train, dataset_validation, dataset_test, (train_indices, valid_indices, test_indices)

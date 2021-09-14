import copy

import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorBucketIDEdgesHierarchical:
    """
    For certain node features, buckets the values. Optionally deletes old values
    """

    def __init__(self, bucket_mapping):
        """
        :param bucket_mapping: Dictionary of structure <name_of_edge_feature>: [<list of increasing boundary values>]
        """
        self.bucket_mapping = bucket_mapping

    def __call__(self, data_in):
        """
        For certain edge features, transform the bucket id and scale -1 to 1 that is specified.

        Example:
            - bucket - [10, 500, 1000], val - "56" -> transformed bucket - "1", regressor - "-0.9"

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training and a list
        of new attribute names added in. Deletes old attribute
        """

        print("DataRawPreProcessorBucketIDEdgesHierarchical: Creating buckets and transforming IDs for data.")

        new_attr_bucket_names = [a + "_bucket" for a in self.bucket_mapping.keys()]
        new_attr_regr_names = [a + "_regr" for a in self.bucket_mapping.keys()]

        for index, graph in progressbar.progressbar(data_in):

            graph_edges = copy.deepcopy(graph.edges)
            for edge in graph_edges:
                for attribute, attr_idx in zip(self.bucket_mapping.keys(), range(len(self.bucket_mapping.keys()))):

                    # Calculate bucket value
                    val = graph.edges[edge][attribute]
                    bucket_id = np.digitize(val, bins=self.bucket_mapping[attribute])  # Contains only 1 item

                    graph.edges[edge][new_attr_bucket_names[attr_idx]] = bucket_id

                    # Calculate the regressor value
                    lower_val = 0 if bucket_id == 0 else self.bucket_mapping[attribute][bucket_id - 1]
                    high_val = self.bucket_mapping[attribute][bucket_id]
                    regr_val = (2.0 * (val - lower_val) / (high_val - lower_val)) - 1.0
                    graph.edges[edge][new_attr_regr_names[attr_idx]] = regr_val

                    del graph.edges[edge][attribute]

        return data_in, new_attr_bucket_names, new_attr_regr_names




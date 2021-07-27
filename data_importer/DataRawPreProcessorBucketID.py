import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorBucketID:
    """
    For certain node features, buckets the values. Optionally deletes old values
    """

    def __init__(self, bucket_mapping):
        """
        :param bucket_mapping: Dictionary of structure <name_of_node_feature>: [<list of increasing boundary values>]
        """
        self.bucket_mapping = bucket_mapping

    def __call__(self, data_in):
        """
        For certain node features, transform the bucket id that is specified.

        Example:
            - bucket - [10, 500, 1000], val - "8" -> transformed val - "0"


        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training and a list
        of new attribute names added in.
        """
        # TODO: update everything
        # TODO: test everything

        print("DataRawPreProcessorBucketID: Creating buckets and transforming IDs for data.")

        for index, graph in progressbar.progressbar(data_in):
            for node in graph.nodes:
                for attribute in self.bucket_mapping.keys():

                    val = graph.nodes[node][attribute]
                    bucket_id = np.digitize(val, bins=self.bucket_mapping[attribute])  # Contains only 1 item

                    graph.nodes[node][attribute] = bucket_id

        return data_in




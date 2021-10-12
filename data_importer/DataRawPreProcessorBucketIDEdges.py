import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorBucketIDEdges:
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
        For certain edge features, transform the bucket id that is specified.

        Example:
            - bucket - [10, 500, 1000], val - "56" -> transformed val - "1"


        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training and a list
        of new attribute names added in.
        """

        print("DataRawPreProcessorBucketID Edges: Creating buckets and transforming IDs for data.")
        print("Using bins: " + str(self.bucket_mapping))

        for index, graph in progressbar.progressbar(data_in):
            for edge in graph.edges:
                for attribute in self.bucket_mapping.keys():

                    val = graph.edges[edge][attribute]
                    bucket_id = np.digitize(val, bins=self.bucket_mapping[attribute])  # Contains only 1 item

                    graph.edges[edge][attribute] = bucket_id

        return data_in




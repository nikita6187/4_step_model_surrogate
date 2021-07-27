import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorBucket:
    """
    For certain node features, buckets the values. Optionally deletes old values
    """

    def __init__(self, bucket_mapping, delete_old_feature):
        """
        :param bucket_mapping: Dictionary of structure <name_of_node_feature>: [<list of increasing boundary values>]
        """
        self.bucket_mapping = bucket_mapping
        self.delete_old_feature = delete_old_feature

    def __call__(self, data_in):
        """
        For certain node features, buckets the values. Optionally deletes old values

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training and a list
        of new attribute names added in.
        """

        print("DataRawPreProcessorBucket: Creating buckets for data.")

        new_att_names = set()

        # TODO: check that for each bucket a value is created

        for index, graph in progressbar.progressbar(data_in):
            for node in graph.nodes:
                for attribute in self.bucket_mapping.keys():

                    val = graph.nodes[node][attribute]
                    bins = np.digitize(val, bins=self.bucket_mapping[attribute])  # Contains only 1 item

                    for idx, bin in zip(range(1, len(self.bucket_mapping[attribute])),
                                        self.bucket_mapping[attribute][1:]):

                        new_att_name = str(attribute) + "_" + str(self.bucket_mapping[attribute][idx - 1]) + "_" + \
                                       str(self.bucket_mapping[attribute][idx])
                        new_att_names.add(new_att_name)

                        if bins == idx:
                            graph.nodes[node][new_att_name] = 1
                        else:
                            graph.nodes[node][new_att_name] = 0

                    # delete old attribute if necessary
                    if self.delete_old_feature:
                        del graph.nodes[node][attribute]

        return data_in, list(new_att_names)




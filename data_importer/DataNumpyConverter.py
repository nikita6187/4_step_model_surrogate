import copy
import sys

import networkx as nx
import numpy as np
import progressbar
import numbers

import tracemalloc
import linecache
import os
from memory_profiler import profile


class DataNumpyConverter:
    """
    - Converts the Networkx objects into numpy arrays
    - Splits data into input and output objects
    """
    def __init__(self, output_attributes):
        self.output_attributes = output_attributes

    def __call__(self, dataset_in, raw_dataset_as_extra=None, original_node_identifier="is_node", ram_saving=False):
        """
        Converts the Networkx objects into numpy arrays.
        NOTE: it discards all edge information, and only takes numeric node information into account. All numerical node
        features are used as input.
        :param dataset_in: List of (index, networkx) digraphs, each a single training sample.
        :param raw_dataset_as_extra: List of (index, networkx) networks, that you want to store in the extra info dic.
        For example, the graphs before they're converted to linegraphs.
        :param original_node_identifier: They name of the attribute which is 1 if the node is original (vs prev edge).
        If not in attrs, then assumes all nodes are original.
        :param ram_saving: If set to True, will omit some data. Might cause errors during vis.
        :return: List of networks, each entry a tuple of
        (index, adjacency_matrix, input_feature_matrix, output_feature_matrix),
        input_features_names, output_feature_names (both in order of used in input_feature_matrix and
        output_feature_matrix respectively)
        """

        print("Data Numpy Converter: Converting networkx to numpy.")

        dataset = []  # List of networks, each entry a tuple of (index, adjacency_matrix, input_feature, output_feature, extras_dic)
        prev_used_input_features = None
        prev_used_output_features = None

        # TODO: delete old samples for memory efficiency
        total_len = len(dataset_in)

        for running_idx in progressbar.progressbar(range(total_len)):

            # TODO: pop
            network_idx, network = dataset_in.pop(0)

            # Get order of nodes for adjacency matrix
            node_order = sorted(network.nodes())

            # Get adjacency matrix
            curr_adj = nx.convert_matrix.to_numpy_array(network, nodelist=node_order, weight=1)

            # First go through nodes and extract special cases
            node_iteration = copy.deepcopy(list(network.nodes))
            original_edges = {}
            for node, node_idx in zip(node_iteration, range(len(node_iteration))):
                if "original_edge" in network.nodes[node].keys():
                    original_edges[node_idx] = network.nodes[node]["original_edge"]
                    del network.nodes[node]["original_edge"]

            # Get node input features
            curr_input_features = []
            curr_output_features = []
            feature_order = sorted(list(network.nodes[list(network.nodes)[0]].keys()))  # Used for feature order
            used_input_features = set()
            used_output_features = set()
            node_order = []
            node_original = []

            for node, node_idx in zip(network.nodes, range(len(network.nodes.keys()))):

                # First add to order record
                node_order.append(node)

                # First check feature order
                curr_feature_order = sorted(list(network.nodes[node].keys()))
                assert curr_feature_order == feature_order, "Data Numpy Converter: Feature ordering not same. " \
                                                            "Check iteration!"

                # get node input features in correct order (excluding output features)
                curr_input_feature = []
                for feature, idx in zip(feature_order, range(len(feature_order))):
                    if feature not in self.output_attributes:
                        feature_val = network.nodes[node][feature]
                        if isinstance(feature_val, numbers.Number):
                            curr_input_feature.append(feature_val)
                            used_input_features.add((feature, idx))

                # get node output features in correct order
                curr_output_feature = []
                for feature, idx in zip(feature_order, range(len(feature_order))):
                    if feature in self.output_attributes:
                        feature_val = network.nodes[node][feature]
                        if isinstance(feature_val, numbers.Number):
                            curr_output_feature.append(feature_val)
                            used_output_features.add((feature, idx))

                # export correctly
                curr_input_features.append(np.expand_dims(np.asarray(curr_input_feature), axis=0))
                curr_output_features.append(np.expand_dims(np.asarray(curr_output_feature), axis=0))

                # configure if original node, used for masking
                if "is_node" in network.nodes[node].keys():
                    if network.nodes[node]["is_node"] > 0:
                        node_original.append(node_idx)
                else:
                    node_original.append(node_idx)

            # convert correctly to matrix
            curr_input_features = np.concatenate(curr_input_features, axis=0)
            curr_output_features = np.concatenate(curr_output_features, axis=0)

            # do assertions
            assert curr_input_features.shape[0] == curr_output_features.shape[0] == curr_adj.shape[0], \
                "Data Numpy Converter: incorrect output shapes"
            used_input_features = sorted(list(used_input_features))
            if prev_used_input_features is None:
                prev_used_input_features = used_input_features
            assert prev_used_input_features == used_input_features, "Data Numpy Converter: inconsistent input features"
            if prev_used_output_features is None:
                prev_used_output_features = used_output_features
            assert prev_used_output_features == used_output_features, \
                "Data Numpy Converter: inconsistent output features"
            if len(dataset) > 0:
                assert curr_input_features.shape[1] == dataset[-1][2].shape[1], \
                    "Data Numpy Converter: inconsistent input feature dims"

            # Create extras dic, and put basics in there
            extras_dic = {
                "networkx_obj": network if not ram_saving else None,
                "node_order": node_order,
                "node_originals_index": node_original,
                "original_nodes_to_edges": original_edges,
                "link_prt_volume": nx.get_edge_attributes(raw_dataset_as_extra[running_idx][1], "link_prt_volume"),
                "link_put_volume_without_walk": nx.get_edge_attributes(raw_dataset_as_extra[running_idx][1],
                                                                       "link_put_volume_without_walk"),
                "zone_adjacency_matrix": self._generate_zone_adj_matrix(network),
            }
            if raw_dataset_as_extra is not None:
                assert network_idx == raw_dataset_as_extra[running_idx][0], "Data Numpy Converter: incorrect indexing"
                extras_dic["networkx_original"] = raw_dataset_as_extra[running_idx][1]  # if not ram_saving else None

                # TODO: comment back in if doesn't work
                """
                if ram_saving:
                    t = raw_dataset_as_extra[running_idx][1]
                    raw_dataset_as_extra[running_idx] = (raw_dataset_as_extra[running_idx][0], None)
                    del t
                """

            # add to total list
            dataset.append((network_idx, curr_adj, curr_input_features, curr_output_features, extras_dic))

            # free up memory
            if ram_saving:
                del network

            """
            # TODO: remove this after finishing testing
            if running_idx > 1000:
                return None, None, None
            """

        prev_used_input_features = [a for a, b in prev_used_input_features]
        prev_used_output_features = [a for a, b in prev_used_output_features]

        return dataset, prev_used_input_features, prev_used_output_features

    def _generate_zone_adj_matrix(self, network):
        # get nodes
        nodes = [x for x, y in network.nodes(data=True)]

        # get all nodes which are zones
        zone_nodes = [x for x, y in network.nodes(data=True) if y["is_zone"] is True]

        # create new network
        g = nx.DiGraph()
        g.add_nodes_from(nodes)

        # add new edges
        for nodea in zone_nodes:
            for nodeb in zone_nodes:
                if nodea != nodeb:
                    g.add_edge(nodea, nodeb)

        # generate scipy sparse adj matrix
        adj = nx.adjacency_matrix(g)

        return adj

    def display_top(self, snapshot, key_type='lineno', limit=3):
        snapshot = snapshot.filter_traces((
            tracemalloc.Filter(False, "<frozen importlib._bootstrap>"),
            tracemalloc.Filter(False, "<unknown>"),
        ))
        top_stats = snapshot.statistics(key_type)

        print("Top %s lines" % limit)
        for index, stat in enumerate(top_stats[:limit], 1):
            frame = stat.traceback[0]
            # replace "/path/to/module/file.py" with "module/file.py"
            filename = os.sep.join(frame.filename.split(os.sep)[-2:])
            print("#%s: %s:%s: %.1f KiB"
                  % (index, filename, frame.lineno, stat.size / 1024))
            line = linecache.getline(frame.filename, frame.lineno).strip()
            if line:
                print('    %s' % line)

        other = top_stats[limit:]
        if other:
            size = sum(stat.size for stat in other)
            print("%s other: %.1f KiB" % (len(other), size / 1024))
        total = sum(stat.size for stat in top_stats)
        print("Total allocated size: %.1f KiB" % (total / 1024))



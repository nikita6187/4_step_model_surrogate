import networkx as nx
import progressbar


class DataRawPreProcessorCreateZoneNodes:
    """
    For each zone creates a new node with bi-directional connection to the previously used node.
    """

    def __init__(self, new_node_offset=(-100, -100), default_node_fill_in_data=None, default_edge_fill_in_data=None):
        self.new_node_offset = new_node_offset

        if default_node_fill_in_data is None:
            self.default_node_fill_in_data = {
                "is_zone": False,
                "employed_car": 0,
                "employed_no_car": 0,
                "workplaces": 0,
                "shopping": 0,
                "others": 0,
                "is_stop": False,
            }
        else:
            self.default_node_fill_in_data = default_node_fill_in_data

        if default_edge_fill_in_data is None:
            self.default_edge_fill_in_data = {
                "bus_line": True,
                "link_type": 1.0,
                "link_length": 0.0,
                "link_prt_capacity": 10000,
                "link_prt_v0": 50.0,
                "link_prt_volume": 0.0,  # TODO: maybe make this the sum of incoming volumes
                "link_put_volume": 0.0,  # TODO: maybe make this the sum of incoming volumes
                "link_put_volume_without_walk": 0.0,  # TODO: maybe make this the sum of incoming volumes
            }
        else:
            self.default_edge_fill_in_data = default_edge_fill_in_data

    def __call__(self, data_in):
        """
        For each zone creates a new node with bi-directional connection to the previously used node.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        print("DataRawPreProcessorLineGraph: Starting line graph conversion")

        data_out = []

        for index, graph in progressbar.progressbar(data_in):

            for node in graph.nodes:
                if graph.nodes[node]["is_zone"] is True:
                    new_node_id = max(list(graph.nodes.keys())) + 1

                    new_dict = dict(graph.nodes[node])
                    graph.add_node(new_node_id)
                    graph.nodes[new_node_id].update(new_dict)

                    # set old attributes appropriately
                    graph.nodes[node].update({**dict(graph.nodes[node]), **self.default_node_fill_in_data})

                    # TODO: set coordinates correctly

                    # TODO: create edges

                    print("test")




        raise NotImplementedError("DataRawPreProcessorBase: Not implemented")




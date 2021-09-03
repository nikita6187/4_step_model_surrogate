import networkx as nx
from pyvis.network import Network
import json


class DataPostProcessorPyTorchGeo:

    def __init__(self):
        self.continue_vis = False

    def apply_values_to_networkx_nodes(self, graph, node_order, values, attribute_name):
        """
        Applies values to provided graph and returns it
        :param graph: Networkx graph
        :param node_order: List of nodes
        :param values: Numpy array of shape [num_nodes, ...], where each slice is a single value for the node in
        node_order
        :param attribute_name: Name of the attribute to be used
        :return: Modified graph
        """

        for node, idx in zip(node_order, range(len(node_order))):
            graph.nodes[node][attribute_name] = values[idx]

        return graph

    def apply_values_to_networkx_edges(self, graph, edge_order, values, attribute_name):
        """
        Applies values to provided graph and returns it
        :param graph: Networkx graph
        :param edge_order: List of edges
        :param values: Numpy array of shape [num_nodes, ...], where each slice is a single value for the edge in
        edge_order
        :param attribute_name: Name of the attribute to be used
        :return: Modified graph
        """

        for edge, idx in zip(edge_order, range(len(edge_order))):
            graph.edges[edge][attribute_name] = values[idx]

        return graph

    def visualize_graph_pyvis(self, graph, viz_path, node_attribute_to_be_label, node_attribute_to_be_group,
                              edge_attribute_weight=None, wait_for_input_to_continue=True, heading="Resulting Network",
                              edge_weight_coefficient=1.0, edge_colour_coefficient=1.0):
        """
        Visualizes graph in pyvis.
        :param graph: Networkx graph
        :param viz_path: Visualisation path to use
        :param node_attribute_to_be_label: Node attribute to be used as label. Rest will shown in hover over.
        :param node_attribute_to_be_group: Node attribute to be used as group, e.g. to mark all the same colour
        :param wait_for_input_to_continue: If set to true, will wait until button is pressed. If "q" is pressed, then
        will skip all further pauses.
        :param edge_attribute_weight: Edge attribute to be used as weight.
        :param edge_weight_coefficient: Scaling of edge attribute for edge weight
        :param edge_colour_coefficient: Scaling of edge attribute for colour map
        :param heading: Heading of the visualisation to be shown.
        """

        if self.continue_vis is True:
            return

        height_width = 2000
        net = Network(height=str(height_width)+'px', width='100%', directed=True, heading=heading)
        net.set_edge_smooth(smooth_type="dynamic")
        colour_map = ["#2B7BE7", "#FDA400", "#FA0A10"]

        # First process nodes
        for nodeid, node_data in graph.nodes(data=True):
            node_title = 'Values:<br>' + json.dumps(node_data, indent="<br>", default=str)
            colour = colour_map[min(len(colour_map) - 1, max(0, int(node_data[node_attribute_to_be_group])))]

            net.add_node(str(nodeid), label=str(node_data[node_attribute_to_be_label]), title=node_title, physics=False,
                         x=node_data["x_coord"] * height_width, y=node_data["y_coord"] * height_width,
                         group=int(node_data[node_attribute_to_be_group]), size=6, color=colour)

        # Then do edges

        for e1, e2, data in graph.edges.data(default=True):
            weight = 1.0
            colour = None

            if edge_attribute_weight is not None:
                weight = (data[edge_attribute_weight] + 1.0) * edge_weight_coefficient
                colour = colour_map[
                    min(len(colour_map) - 1, max(0, int(data[edge_attribute_weight] * edge_colour_coefficient)))]

            net.add_edge(str(e1), str(e2), title='Values:<br>' + json.dumps(data, indent="<br>", default=str),
                         width=weight, color=colour)

        net.show(viz_path)

        # Process user input
        if wait_for_input_to_continue:
            inp = input('Press when ready for next visualization in validation. Press "q" to skip the rest. \n')
            if inp.lower() == "q":
                self.continue_vis = True
                print("Skipping further visualisations.")




from data_importer.DataRawPreProcessorBase import DataRawPreProcessorBase
import networkx as nx
import matplotlib.pyplot as plt
import json


class DataRawPreProcessorVisualize(DataRawPreProcessorBase):
    """
    Visualizes a single data input.
    """

    def __init__(self, id_to_visualize, node_attribute_to_visualize=None, edge_attribute_to_visualize=None):
        """
        Init to state which graph to visualize.
        :param id_to_visualize: ID of graph. If ID is not found an error is raised.
        :param node_attribute_to_visualize: Optionally, specify string name of attribute to visualize. Set to True to
        visualize all attributes.
        edge_attribute_to_visualize: Optionally, specify string name of attribute to visualize. Must be numeric. Will
        be converted to colour.
        """
        self.id_to_visualize = id_to_visualize
        self.node_attribute_to_visualize = node_attribute_to_visualize
        self.edge_attribute_to_visualize = edge_attribute_to_visualize

    def __call__(self, data_in):
        """
        Processes final data before sending into training.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        G = None

        for i in range(len(data_in)):
            id_g, graph = data_in[i]

            if id_g == self.id_to_visualize:
                G = graph
                break

        assert G is not None, "DataRawPreProcessorVisualize: Graph ID not found!"

        pos_x = nx.get_node_attributes(G, 'x_coord')
        pos_y = nx.get_node_attributes(G, 'y_coord')

        node_labels = None
        if self.node_attribute_to_visualize is not None:
            if self.node_attribute_to_visualize is True:
                node_labels = {}
                for node in G.nodes.keys():
                    node_labels[node] = json.dumps(G.nodes[node], indent=0)
            else:
                node_labels = nx.get_node_attributes(G, self.node_attribute_to_visualize)
                for node in node_labels.keys():
                    node_labels[node] = str(node) + " : " + str(node_labels[node])

        pos = {i: (pos_x[i], pos_y[i]) for i in pos_x.keys()}

        colors = None
        weights = None

        if self.edge_attribute_to_visualize is not None:
            norm_col = max([G[u][v][self.edge_attribute_to_visualize] for u, v in G.edges])
            norm_weight = max([G[u][v][self.edge_attribute_to_visualize] for u, v in G.edges]) / 3

            colors = [(G[u][v][self.edge_attribute_to_visualize] / norm_col, 0, 0) for u, v in G.edges]
            weights = [G[u][v][self.edge_attribute_to_visualize] / norm_weight for u, v in G.edges]

        nx.draw(G, pos=pos, font_weight='bold',
                connectionstyle='arc3, rad = 0.09', labels=node_labels,
                edge_color=colors, width=weights, with_labels=True, font_size=6, font_color=(0.3, 0.3, 0.0))

        plt.show()

        return data_in


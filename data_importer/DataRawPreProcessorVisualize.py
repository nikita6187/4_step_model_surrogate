from data_importer.DataRawPreProcessorBase import DataRawPreProcessorBase
import networkx as nx
import matplotlib.pyplot as plt


class DataRawPreProcessorVisualize(DataRawPreProcessorBase):
    """
    Visualizes a single data input.
    """

    def __init__(self, id_to_visualize, node_attribute_to_visualize=None, edge_attribute_to_visualize=None):
        """
        Init to state which graph to visualize.
        :param id_to_visualize: ID of graph. If ID is not found an error is raised.
        :param node_attribute_to_visualize: Optionally, specify string name of attribute to visualize.
        """
        self.id_to_visualize = id_to_visualize
        self.node_attribute_to_visualize = node_attribute_to_visualize
        self.edge_attribute_to_visualize = edge_attribute_to_visualize

    def process_data(self, data_in):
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
            node_labels = nx.get_node_attributes(G, self.node_attribute_to_visualize)

        pos = {i: (pos_x[i], pos_y[i]) for i in pos_x.keys()}

        colors = None
        weights = None

        if self.edge_attribute_to_visualize is not None:
            edge_attributes = nx.get_edge_attributes(G, self.edge_attribute_to_visualize)

            norm_col = max([G[u][v][self.edge_attribute_to_visualize] for u, v in G.edges])
            norm_weight = max([G[u][v][self.edge_attribute_to_visualize] for u, v in G.edges]) / 3

            colors = [(G[u][v][self.edge_attribute_to_visualize] / norm_col, 0, 0) for u, v in G.edges]
            weights = [G[u][v][self.edge_attribute_to_visualize] / norm_weight for u, v in G.edges]

        nx.draw(G, pos=pos, font_weight='bold',
                connectionstyle='arc3, rad = 0.09', labels=node_labels,
                edge_color=colors, width=weights)



        plt.show()

        return data_in


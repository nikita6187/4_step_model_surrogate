import networkx as nx
import numpy as np
import progressbar


class DataRawPreProcessorAddEdgeDirection:
    """
    Adds x_direction and y_direction attributes to edges.
    """

    def __call__(self, data_in):
        """
        Adds x_direction and y_direction attributes to edges.

        :param data_in: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        :return: List of tuples (index, networkx digraph). Each item is one sample to be used in training.
        """

        print("DataRawPreProcessorAddEdgeDirection: Adding edge directions")

        for index, graph in progressbar.progressbar(data_in):
            for edge in graph.edges:
                # TODO: get start and end pos
                node_start, node_end = edge
                start_pos_x = graph.nodes[node_start]['x_coord']
                start_pos_y = graph.nodes[node_start]['y_coord']
                end_pos_x = graph.nodes[node_end]['x_coord']
                end_pos_y = graph.nodes[node_end]['y_coord']

                # TODO: get difference
                dir_unnormed = np.asarray([end_pos_x, end_pos_y]) - np.asarray([start_pos_x, start_pos_y])

                # TODO: normalize
                dir_normed = dir_unnormed / np.linalg.norm(dir_unnormed, ord=2)

                # TODO: add to graph
                graph.edges[edge]['x_dir'] = float(dir_normed[0])
                graph.edges[edge]['y_dir'] = float(dir_normed[1])

        return data_in




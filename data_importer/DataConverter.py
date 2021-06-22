import networkx as nx
import pickle
import json
import os
import progressbar
import matplotlib.pyplot as plt
import re


class DataConverter:
    """
    Class that should be run once after creating JSON dataset.
    Takes as input the raw json data, and saves it as a pickle object of a list of networkx graphs.
    Allow to import multiple folders.
    """

    def __init__(self, paths_to_data_folder, path_to_save_pickle_object):
        self.paths_to_data_folder = paths_to_data_folder
        self.path_to_save_pickle_object = path_to_save_pickle_object
        self.list_of_networkx_graphs = []

    def __call__(self, draw=False):

        print("Data Converter: Starting to process JSON data to networkx objects")
        index = 0

        for data_path in self.paths_to_data_folder:

            # Find json files
            json_files = [pos_json for pos_json in os.listdir(data_path) if pos_json.endswith('.json')]
            assert len(json_files) != 0, "Data Converter: No JSON files found in following data path: " + str(data_path)
            json_files = self._sort_human(json_files)

            # Go through each one, load in and convert to networkx object
            for json_file_path in progressbar.progressbar(json_files):

                with open(os.path.join(data_path, json_file_path)) as json_file:
                    curr_network = json.load(json_file)

                # set index
                index +=1

                # Add nodes
                G = nx.DiGraph()
                nodes = [(int(n), curr_network["nodes"][n]) for n in curr_network["nodes"].keys()]
                G.add_nodes_from(nodes)

                # Add links
                edges = [(int(curr_network["links"][n]["forward"]["origin_node_id"]),
                          int(curr_network["links"][n]["forward"]["destination_node_id"]),
                          curr_network["links"][n]["forward"])
                         for n in curr_network["links"].keys()]
                edges.extend([(int(curr_network["links"][n]["backward"]["origin_node_id"]),
                              int(curr_network["links"][n]["backward"]["destination_node_id"]),
                              curr_network["links"][n]["backward"])
                                for n in curr_network["links"].keys()])
                G.add_edges_from(edges)

                # Add zone info to appropriate nodes
                for zone_id in curr_network["zones"].keys():
                    # Assume we only have 1 connected node
                    connected_node = int(curr_network["zones"][zone_id]["connected_nodes"][0])

                    base_dic = curr_network["zones"][zone_id]
                    base_dic["is_zone"] = True
                    nx.set_node_attributes(G, {connected_node: base_dic})

                # Add stop info into appropriate zone
                for stop_id in curr_network["stops"].keys():
                    connected_node = int(curr_network["stops"][stop_id]["node"])
                    nx.set_node_attributes(G, {connected_node: {"is_stop": True}})

                # fill in 0 attributes for non-zone/stop nodes
                for node in G.nodes:
                    if "is_zone" not in G.nodes[node]:
                        nx.set_node_attributes(G, {node: {"is_zone": False,
                                                          "connected_nodes": None,
                                                          "employed_car": 0,
                                                          "employed_no_car": 0,
                                                          "workplaces": 0,
                                                          "shopping": 0,
                                                          "others": 0
                                                          }})

                    if "is_stop" not in G.nodes[node]:
                        nx.set_node_attributes(G, {node: {"is_stop": False}})

                # save graph in list
                self.list_of_networkx_graphs.append((index, G))

                # Draw graph
                if draw:
                    pos_x = nx.get_node_attributes(G, 'x_coord')
                    pos_y = nx.get_node_attributes(G, 'y_coord')
                    pos = {i: (pos_x[i], pos_y[i]) for i in pos_x.keys()}
                    nx.draw(G,  pos=pos, font_weight='bold',
                            connectionstyle='arc3, rad = 0.09')
                    plt.show()

        self._save_list()

    def _save_list(self):
        with open(self.path_to_save_pickle_object, 'wb') as handle:
            pickle.dump(self.list_of_networkx_graphs, handle)

    def _sort_human(self, l):
        convert = lambda text: float(text) if text.isdigit() else text
        alphanum = lambda key: [convert(c) for c in re.split('([-+]?[0-9]*\.?[0-9]*)', key)]
        l.sort(key=alphanum)
        return l


# Testing
paths_to_data = [r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_generation\synthetic\datasets\linear_node_15_80_10k\\2021_06_04___09_08_04\generated_json\\"]
path_to_save_pickle_object = r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_importer\data\test.pickle"
dc = DataConverter(paths_to_data, path_to_save_pickle_object)()










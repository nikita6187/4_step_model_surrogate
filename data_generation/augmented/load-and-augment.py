import platform
import win32com.client as com
import os
import random
import numpy as np
import math
import datetime
import csv
import time
import sys
import json
sys.path.append("..")
from network_saver import NetworkSaver
from zone_generator import ZoneGenerator
import pickle
import networkx as nx


# Timing
init_time = datetime.datetime.now()

# Import dataset path
path_to_current_runner = sys.argv[1]
path_to_configs = sys.argv[2]
dataset_path = sys.argv[3]



# Load VISUM
Visum = com.Dispatch("Visum.Visum.210")

# Load default network
Visum.LoadVersion("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\basic-canvas-full4SM.VER")


class LoadTNTPNetwork:

    def __init__(self):
        self.nodes = {}
        self.links = {}
        self.zones = []
        self.networkx = None

    def load_nodes(self, path_to_file, max_nr_to_make=np.inf, coordinate_scaling=100000.0):
        # Can be directly imported as CSV
        row_id = 0

        with open(path_to_file) as csvfile:
            reader = csv.reader(csvfile, delimiter='\t')
            for row in reader:
                # Skip first row
                row_id += 1
                if row_id == 1:
                    continue

                if row_id >= max_nr_to_make:
                    break
                
                # Parse as new node
                node_id = row[0]
                x_coord = float(row[1]) * coordinate_scaling
                y_coord = float(row[2]) * coordinate_scaling
                
                # new node
                new_node = {'id' : int(node_id), 'x_coord' : x_coord, 'y_coord' : y_coord, 'outgoing_link_ids': [], 'incoming_link_ids': []}

                self.nodes[int(node_id)] = new_node
    
    def load_links(self, path_to_file, max_nr_to_make=np.inf, capacity_scaling=1.0):
        # Can be directly imported as CSV
        row_id = 0

        with open(path_to_file) as csvfile:
            reader = csv.reader(csvfile, delimiter='\t')
            for row in reader:
                
                # Skip first nines rows
                if row_id <= 9:
                    row_id += 1
                    continue

                if row_id >= max_nr_to_make:
                    break
                
                # Parse as new node
                link_id = row_id
                node_start = row[1]
                node_end = row[2]
                capacity = float(row[3]) * capacity_scaling
                raw_type = row[10]
                
                # TODO: other values often have weird values in data

                # Create new link if node id already there
                if node_start.isdigit() and node_end.isdigit() and int(node_end) in self.nodes.keys() and int(node_start) in self.nodes.keys():
                    
                    # new link
                    new_link = {'id' : int(link_id), 'node_start' : int(node_start), 'node_end' : int(node_end),
                                'capacity' : capacity, 'raw_type': raw_type}

                    self.links[int(link_id)] = new_link
                    self.nodes[int(node_start)]["outgoing_link_ids"].append(int(link_id))
                    self.nodes[int(node_end)]["incoming_link_ids"].append(int(link_id))

                    row_id += 1

    def load_zones(self, path_to_file):
        
        # Only reading first line as the rest is trip data (takes long time to parse and don't have corresponding socio-economic data)
        f = open(path_to_file)
        first = f.readline()
        f.close()

        s = int(first.split("<NUMBER OF ZONES>")[1].rstrip("\n"))
        self.zones = list(range(s + 1))


# TODO: finish XML network
# TODO: test
# TODO: add switch
class LoadXMLNetwork:

    def __init__(self):
        self.nodes = {}
        self.links = {}
        self.zones = []
        self.networkx = None

    def load_nodes(self, path_to_file, coordinate_scaling=1.0):
        # Load pre-processed pickle file
        with open(path_to_file, 'rb') as handle:
            self.nodes = pickle.load(handle)

    def load_links(self, path_to_file):
        # Load pre-processed pickle file
        with open(path_to_file, 'rb') as handle:
            self.links = pickle.load(handle)

    def load_networkx(self, path_to_file):
        # Load pre-processed pickle file
        with open(path_to_file, 'rb') as handle:
            self.networkx = pickle.load(handle)


class NetworkGenerator:

    def __init__(self, loader, number_of_total_nodes, seed, node_to_zone_ratio=0.1, max_population=1000, max_work=1000,
                 nr_buslines_per_zone=1, headway_secs=1200.0):
        # Env setup
        random.seed(seed)
        np.random.seed(seed)

        # Loader
        self._loader = loader
        self.number_of_total_nodes = number_of_total_nodes
        self.nr_zones = round(self.number_of_total_nodes * node_to_zone_ratio) + 1

        # Generation
        self.zone_offset_x = 100.0
        self.zone_offset_y = 100.0
        self.max_population = max_population
        self.max_work = max_work
        self.zone_generator = ZoneGenerator(self.nr_zones, seed=seed)
        
        # Stop data
        self.stops = []
        self.stop_areas = []
        self.stop_points = []
        self.zone_stop_points = {}
        self.nr_buslines_per_zone = nr_buslines_per_zone
        self.bus_lines = []
        self.bus_line_routes = []
        self.headway_secs = headway_secs
        self.zones_connected_buslines = []

        # Network
        self.node_ids_to_generate = []
        self.link_ids_to_generate = []
        self.zones_nodes = []

        # Visum
        self.visum_nodes = {}
        self.visum_links = []
        self.visum_links_node_pairs = []
        self.id_to_visum_node = {}
        self.visum_zones = []

        # Debug info
        self._node_growing_reset_generated_nodes = 0
        self._node_growing_reset_complete = 0
    
    def generate(self, link_mapping):
        self.select_node_and_grow()
        self.generate_network_visum(link_mapping)
        self.generate_zone_nodes()
        self.generate_zones()
        self.generate_stops()
        self.generate_bus_lines()

    def _select_nodes_random_walk(self, max_iteration_ratio):
        # Note: not very good runtime, useful only for small graphs (~ <=200 nodes)

        # Loop breakers
        max_iter = self.number_of_total_nodes * max_iteration_ratio

        print("#nodes to make: " + str(self.number_of_total_nodes))

        # Start with random node that has at least 1 outgoing edge
        current_edge_nodes = [random.choice(
            [x for x in self._loader.nodes.keys() if len(self._loader.nodes[x]["outgoing_link_ids"]) > 2])]

        if current_edge_nodes is []:
            current_edge_nodes = [random.choice(
                [x for x in self._loader.nodes.keys() if len(self._loader.nodes[x]["outgoing_link_ids"]) > 0])]
        self.node_ids_to_generate.extend(current_edge_nodes)

        # Add new nodes to subnetwork via a sort of random walk with multiple walking points
        iteration = 0
        current_node = current_edge_nodes[0]

        while len(self.node_ids_to_generate) < self.number_of_total_nodes and iteration < max_iter:

            print("Node ids to gen: " + str(len(self.node_ids_to_generate)))

            # Increase iter
            iteration += 1

            # Generate potential edge nodes
            potential_edge_nodes = [x for x in current_edge_nodes if
                                    len(self._loader.nodes[x]["outgoing_link_ids"]) + len(
                                        self._loader.nodes[x]["incoming_link_ids"]) > 1]

            if len(potential_edge_nodes) == 0:
                # Try existing nodes if we haven't done that yet
                potential_edge_nodes = [x for x in self.node_ids_to_generate if
                                        len(self._loader.nodes[x]["outgoing_link_ids"]) + len(
                                            self._loader.nodes[x]["incoming_link_ids"]) > 1 and
                                        len(set(self._loader.nodes[x]["outgoing_link_ids"]).union(
                                            set(self._loader.nodes[x]["incoming_link_ids"])) - set(
                                            self.link_ids_to_generate)) > 0]
                self._node_growing_reset_generated_nodes += 1

            if len(potential_edge_nodes) == 0:
                # Else try selecting a new random edge node from existing nodes
                potential_edge_nodes = [random.choice(
                    [x for x in self._loader.nodes.keys() if len(self._loader.nodes[x]["outgoing_link_ids"]) > 0])]
                self.node_ids_to_generate.append(current_node)
                self._node_growing_reset_complete += 1

            # Select a node from edge nodes
            current_node = random.choice(potential_edge_nodes)

            # Select random outgoing link which we haven't created yet
            links_to_use = self._loader.nodes[current_node]["outgoing_link_ids"]
            links_to_use.extend(self._loader.nodes[current_node]["incoming_link_ids"])
            new_edge = random.choice(links_to_use)

            # Add both to list to generate
            if self._loader.links[new_edge]["node_end"] not in self.node_ids_to_generate:
                self.node_ids_to_generate.append(self._loader.links[new_edge]["node_end"])

            if self._loader.links[new_edge]["node_start"] not in self.node_ids_to_generate:
                self.node_ids_to_generate.append(self._loader.links[new_edge]["node_start"])

            if new_edge not in self.link_ids_to_generate:
                self.link_ids_to_generate.append(new_edge)

            # Update edge nodes
            # TODO: check if we should do anything here

            current_edge_nodes.append(self._loader.links[new_edge]["node_end"])

    def _select_nodes_dfs(self, max_iteration_ratio, tol=0.9):
        # do this with networkx

        #  1. do dfs from random node, ensuring number of nodes by cycling max depth
        start_node = random.choice(
            [x for x in self._loader.nodes.keys() if len(self._loader.nodes[x]["outgoing_link_ids"]) > 2])

        nodes = []
        iteration = 0

        # TODO: set upper limit on #nodes

        while iteration < max_iteration_ratio:
            edges = nx.bfs_edges(self._loader.networkx, start_node, depth_limit=iteration * 2)
            nodes = [start_node] + [v for u, v in edges]

            if len(nodes) >= self.number_of_total_nodes * tol:
                break

            iteration += 1

        # 2. extract via subgraph and save appropriately
        subgraph = self._loader.networkx.subgraph(nodes)

        for node in subgraph.nodes():
            self.node_ids_to_generate.append(node)

        for edge in subgraph.edges():
            self.link_ids_to_generate.append(subgraph.edges[edge]['internal_id'])

    def select_node_and_grow(self, max_iteration_ratio=15):
        if loader.networkx is not None:
            self._select_nodes_dfs(max_iteration_ratio)
        else:
            self._select_nodes_random_walk(max_iteration_ratio)

    def generate_network_visum(self, link_mapping):
        
        # Remove duplicates
        self.node_ids_to_generate = list(set(self.node_ids_to_generate))
        self.link_ids_to_generate = list(set(self.link_ids_to_generate))

        # Generate nodes
        for node_id in self.node_ids_to_generate:
            # Add new node, but only use first 11 digits (due to VISUM issues)
            new_node = Visum.Net.AddNode(node_id, XCoord=float(self._loader.nodes[node_id]["x_coord"]),
                                         YCoord=float(self._loader.nodes[node_id]["y_coord"]))

            self.visum_nodes[node_id] = new_node
            self.id_to_visum_node[node_id] = new_node

        # Generate links
        for link_id in self.link_ids_to_generate:

            start = self._loader.links[link_id]["node_start"]
            end = self._loader.links[link_id]["node_end"]

            if (start, end) not in self.visum_links_node_pairs and (end, start) not in self.visum_links_node_pairs:

                link_type = link_mapping[str(self._loader.links[link_id]["raw_type"])]

                new_link = Visum.Net.AddLink(link_id, start, end, link_type)
                new_link_reverse = Visum.Net.Links.ItemByKey(end, start)

                # Set link type
                new_link.SetAttValue("RAW_TYPE", self._loader.links[link_id]["raw_type"])
                new_link_reverse.SetAttValue("RAW_TYPE", self._loader.links[link_id]["raw_type"])
                # TODO: need to set att on backward link as well

                self.visum_links_node_pairs.append((start, end))
                self.visum_links.append(new_link)

    def get_distance_between_nodes(self, node_id_a, node_id_b):

        a_x = self._loader.nodes[node_id_a]["x_coord"]
        a_y = self._loader.nodes[node_id_a]["y_coord"]
        b_x = self._loader.nodes[node_id_b]["x_coord"]
        b_y = self._loader.nodes[node_id_b]["y_coord"]
        dist = np.linalg.norm(np.asarray([a_x - b_x, a_y - b_y]))
        return dist

    def generate_zone_nodes(self, max_tries=10):

        # Really hacky approach but should work
        # Randomly select max_tries nr of selections and pick the one with the highest min distance

        def _randomly_select_zones(number_to_select):
            return random.sample(self.node_ids_to_generate, number_to_select)

        def _get_min_distance(selection):
            min_dist = np.inf
            o_a = None
            o_b = None

            for nodeA in selection:
                for nodeB in selection:
                    if nodeA != nodeB:
                        dist = self.get_distance_between_nodes(nodeA, nodeB)
                        if dist < min_dist:
                            min_dist = dist
                            o_a = nodeA
                            o_b = nodeB
            return min_dist
        
        sel = []

        for try_id in range(max_tries):
            sel.append(_randomly_select_zones(self.nr_zones))

        sel_crit = [_get_min_distance(s) for s in sel]
        best_sel = np.argmax(sel_crit)

        self.zones_nodes = sel[best_sel]

        # TODO: taking really long time

    def generate_zones(self):

        new_zone_nodes = {}

        # add zones to selected nodes and their links
        for node_zone, zone_id in zip(self.zones_nodes, range(len(self.zones_nodes))):

            # Use zone generator
            new_zone = self.zone_generator.create_zone(Visum=Visum, zone_id=zone_id + 1,
                                                       x_coord=self._loader.nodes[node_zone]["x_coord"] + self.zone_offset_x,
                                                       y_coord=self._loader.nodes[node_zone]["y_coord"] + self.zone_offset_y,
                                                       connected_node=self.id_to_visum_node[node_zone])

            self.visum_zones.append(new_zone)
            new_zone_nodes[node_zone] = new_zone
        
        self.zones_nodes = new_zone_nodes

    def generate_stops(self):

        # Create a stop at each zone node

        for node_idx in self.zones_nodes.keys():
            
            node = self.visum_nodes[node_idx]
            node_id = node_idx

            stop_idx = len(self.stops) + 1
            stop_area_idx = len(self.stop_areas) + 1
            stop_point_idx = len(self.stop_points) + 1

            new_stop = Visum.Net.AddStop(stop_idx)
            new_stop_area = Visum.Net.AddStopArea( stop_area_idx, new_stop, node)
            new_stop_point = Visum.Net.AddStopPointOnNode( stop_point_idx, new_stop_area, node)

            self.stops.append(new_stop)
            self.stop_areas.append(new_stop_area)
            self.stop_points.append(new_stop_point)

            self.zone_stop_points[int(self.zones_nodes[node_idx].AttValue("NO"))] = new_stop_point

    def _select_random_zone_based_on_prio(self):

        zones_prio = [(zone, self.zone_generator.get_zone_prio(zone)) for zone in self.visum_zones]
        zones_prio = sorted(zones_prio, key=lambda tup: tup[1], reverse=True)

        # Generate distribution from priorioty
        zones_prio_dist = [t[1] for t in zones_prio]
        zones_prio_dist_sum = sum(zones_prio_dist)
        zones_prio_dist = [t / zones_prio_dist_sum for t in zones_prio_dist]
        for i in range(1, len(zones_prio_dist)):
            zones_prio_dist[i] = zones_prio_dist[i] + zones_prio_dist[i - 1]

        # Select random zone
        ran1 = random.random()
        zoneAIdx = None
        for idx2 in range(len(zones_prio)):
            if idx2 == 0 and ran1 < zones_prio_dist[0]:
                zoneAIdx = 0
                break

            if ran1 < zones_prio_dist[idx2]:
                zoneAIdx = idx2
                break

        return zones_prio[zoneAIdx][0]

    def generate_bus_lines(self):
        
        # First set route search parameters
        
        #routesearchparameters = Visum.CreateNetReadRouteSearchTSys()
        routesearchparameters = Visum.IO.CreateNetReadRouteSearchTSys()
        # routesearchparameters.SearchShortestPath(1,False,False, 2,0,1)  # Function deprecated?

        routesearchparameters.SetAttValue("ShortestPathCriterion", 3)
        routesearchparameters.SetAttValue("IncludeBlockedLinks", True)
        routesearchparameters.SetAttValue("IncludeBlockedTurns", True)
        routesearchparameters.SetAttValue("MaxDeviationFactor", 1000)          #?-> np.inf = infinity, funktioniert jedoch in PTV Visum nicht. Empfehlung: 1000.
        routesearchparameters.SetAttValue("WhatToDoIfShortestPathNotFound", 0)
        routesearchparameters.SetAttValue("WhatToDoIfStopPointIsBlocked", 2)
        routesearchparameters.SetAttValue("UseExistingLineRoutesForRouting", True)
        routesearchparameters.SetAttValue("ChangeLinkTypeOfOpenedLinks", False)
        routesearchparameters.SetAttValue("DeleteOldLineRoutes", False)
        routesearchparameters.SetAttValue("WhatToDoIfStopPointNotFound", 0)
        # routesearchparameters.SetAttValue("HowToHandleIncompleteRoute", 0)

        direction1 = Visum.Net.Directions.ItemByKey(">")
        direction2 = Visum.Net.Directions.ItemByKey("<")

        # Start loop to make bus lines
        nr_bus_lines_to_make = round(self.nr_buslines_per_zone * len(self.visum_zones))

        for idx in range(nr_bus_lines_to_make):

            new_line = Visum.Net.AddLine("bus line " + str(idx + 1), "B")

            # Bus routes, create forward and backward in one go

            # select randomly two zones based on their priority and their stop point
            zoneA = self._select_random_zone_based_on_prio()
            zoneB = self._select_random_zone_based_on_prio()
            
            if zoneA == zoneB or (zoneA, zoneB) in self.zones_connected_buslines or (zoneB, zoneA) in self.zones_connected_buslines:
                continue

            stoppoint1 = self.zone_stop_points[zoneA.AttValue("NO")]
            stoppoint2 = self.zone_stop_points[zoneB.AttValue("NO")]
            
            # Create routes

            # Get shortest route manually (as VISUM doesn't work correctly here)
            Visum.Analysis.RouteSearchPrT.Clear()
            new_routetest = Visum.CreateNetElements()
            new_routetest.Add(self.visum_nodes[stoppoint1.AttValue("NodeNo")])
            new_routetest.Add(self.visum_nodes[stoppoint2.AttValue("NodeNo")])

            Visum.Analysis.RouteSearchPrT.Execute(new_routetest, "C", 3)
            nodes_along_route = list(Visum.Analysis.RouteSearchPrT.NodeChainPrT.GetAll)  # Returns a list of nodes

            # First do forward
            new_routeforward = Visum.CreateNetElements()
            new_routeforward.Add(stoppoint1)
            for node_idx in range(1, len(nodes_along_route) - 1):
                new_routeforward.Add(nodes_along_route[node_idx])
            new_routeforward.Add(stoppoint2)

            # Next do backward
            new_routebackward = Visum.CreateNetElements()
            new_routebackward.Add(stoppoint2)
            for node_idx in reversed(range(1, len(nodes_along_route) - 1)):
                new_routebackward.Add(nodes_along_route[node_idx])
            new_routebackward.Add(stoppoint1)

            # Create line routes
            lineroute1 = Visum.Net.AddLineRoute("lineroute " + str(2 * idx + 1), new_line, direction1, new_routeforward, routesearchparameters)
            lineroute2 = Visum.Net.AddLineRoute("lineroute " + str(2 * idx + 2), new_line, direction2, new_routebackward, routesearchparameters)

            # Add to internal system
            self.bus_lines.append(new_line)
            self.bus_line_routes.append(lineroute1)
            self.bus_line_routes.append(lineroute2)
            self.zones_connected_buslines.append((zoneA, zoneB))

            # add timeprofiles
            tp1 = Visum.Net.AddTimeProfile("timeprofile " + str(2 * idx + 1), lineroute1)
            tp2 = Visum.Net.AddTimeProfile("timeprofile " + str(2 * idx + 2), lineroute2)

            tp1.SetAttValue("HEADWAY", self.headway_secs)
            tp2.SetAttValue("HEADWAY", self.headway_secs)


# Load in parameters
while os.access(path_to_current_runner, os.W_OK) is False:
    time.sleep(0.05)

with open(path_to_current_runner, 'r') as outfile:
    data = json.load(outfile)
    current_run_index = data["run"]
    data["run"] += 1

with open(path_to_current_runner, 'w') as outfile:
    json.dump(data, outfile)

with open(path_to_configs, 'r') as outfile:
    config_data_all = json.load(outfile)
    config = config_data_all[str(current_run_index)]


# Load real network

if "xml_loader" in config.keys():
    loader = LoadXMLNetwork()
    loader.load_nodes(config["node_path"], coordinate_scaling=float(config["coordinate_scaling"]))
    loader.load_links(config["net_path"])
    loader.load_networkx(config["networkx_path"])
else:
    loader = LoadTNTPNetwork()
    loader.load_nodes(config["node_path"], coordinate_scaling=float(config["coordinate_scaling"]))
    loader.load_links(config["net_path"])
    # loader.load_zones(config["zone_path"])


# Generate network
generator = NetworkGenerator(loader, number_of_total_nodes=config["nr_nodes"], seed=config["seed"])
generator.generate(config["link_mapping"])

# Run 4SM
try:
    Visum.Procedures.Execute()

except Exception as e:
    print(str(current_run_index) + " " + str(e))


# Save VISUM file
dataset_path_absolute = os.path.abspath(dataset_path)
path_to_save = dataset_path_absolute + "\\generated_visum\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".VER"
Visum.SaveVersion(path_to_save)

# Save network data to a json file
saver = NetworkSaver()
path_to_save_json = dataset_path + "generated_json/" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".json"
saver.save(generator.headway_secs, path_to_save_json, Visum)


# print("Needed time: " + str(time.time() - init_time))

import platform
import win32com.client as com
import os
import random
import numpy as np
import math
import datetime
import time
import json
import sys
sys.path.append("..")
from network_saver import NetworkSaver
from zone_generator import ZoneGenerator


# Import dataset path
path_to_current_runner = sys.argv[1]
path_to_configs = sys.argv[2]
dataset_path = sys.argv[3]

# Visum loading
init_time = time.time()

visum_init_time = time.time()
Visum = com.Dispatch("Visum.Visum.210")
C = com.constants

# Load default network
Visum.LoadVersion(r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_generation\synthetic\basic-canvas-full4SM.VER")
total_visum_time = time.time() - visum_init_time


class GenerateNetwork:

    def __init__(self, seed, nr_nodes_min=50, nr_nodes_max=80, node_to_zone_ratio=0.1, node_generation_range=4000.0,
                 zone_offset_x=100.0, zone_offset_y=0.0, max_population=1000, max_work=1000, nr_buslines_per_zone=1,
                 headway_secs=1200.0, route_n_neighbours=7, route_more_varied=False, link_type_major=1,
                 link_type_minor=2, minor_roads_to_nodes_ratio=0.0, minor_non_connected_roads_to_nodes_ratio=0.1):
        # Env setup
        random.seed(seed)
        np.random.seed(seed)
    
        # Init basics
        self.base_x_coord = 1266395.591592
        self.base_y_coord = 6125738.758535
        self.node_generation_range = node_generation_range

        # Network data
        self.nodes = []
        self.links = []
        self.zones = []
        self.zones_nodes = []
        self.zones_connected = []
        self.nodes_connected = []
        self.nodes_coordinates = {}

        self.link_id = 1
        self.node_id = 1
        self.link_type_major = link_type_major
        self.link_type_minor = link_type_minor

        # Route search data
        self.route_n_neighbours = route_n_neighbours
        self.route_more_varied = route_more_varied
        self.minor_roads_to_nodes_ratio = minor_roads_to_nodes_ratio
        self.minor_non_connected_roads_to_nodes_ratio = minor_non_connected_roads_to_nodes_ratio

        # Nr of nodes to generate
        self.nr_nodes = random.randint(nr_nodes_min, nr_nodes_max)

        # Nr of zones to generate based on number of nodes
        self.nr_zones = round(self.nr_nodes * node_to_zone_ratio) + 1
        self.radius = None
        self.zone_offset_x = zone_offset_x
        self.zone_offset_y = zone_offset_y
        self.max_population = max_population
        self.max_work = max_work
        self.zones_connected = []
        self.zone_generator = ZoneGenerator(self.nr_zones, seed=seed)

        # Stop data
        self.stops = []
        self.stop_areas = []
        self.stop_points = []
        self.zone_stop_points = {}
        
        # Bus line data
        self.nr_buslines_per_zone = nr_buslines_per_zone
        self.bus_lines = []
        self.bus_line_routes = []
        self.zones_connected_buslines = []
        self.headway_secs = headway_secs

    def generate_network(self):
        self._generate_nodes()
        self._generate_zones_nodes()
        self._generate_zones()
        self._create_main_routes()
        self._create_side_routes()
        self._create_side_routes_non_connected()
        self._delete_nodes_without_links()
        self._split_links()

        self._create_stops()
        self._create_bus_lines()
    
    def _generate_nodes(self):
        for i in range(self.nr_nodes):
            xcoord = self.base_x_coord + random.uniform(-self.node_generation_range, self.node_generation_range)
            ycoord = self.base_y_coord + random.uniform(-self.node_generation_range, self.node_generation_range)
            new_node = Visum.Net.AddNode(i + 1, XCoord=xcoord, YCoord=ycoord)
            self.nodes.append(new_node)
            self.nodes_coordinates[str(new_node)] = np.asarray([xcoord, ycoord])
            self.node_id += 1

        self.radius = self.get_network_radius()

    def get_distance_between_nodes(self, nodeA, nodeB):
        # Hacky distance solution
        # WARNING: IT DOES NOT RETURN THE DISTANCE IN ANY USEFUL UNIT!!

        a_coord = self.nodes_coordinates[str(nodeA)]
        b_coord = self.nodes_coordinates[str(nodeB)]

        ret = np.linalg.norm(a_coord - b_coord)
        return ret
    
    def get_network_radius(self):

        max_dist = 0.0
        o_a = None
        o_b = None

        for nodeA in self.nodes:
            for nodeB in self.nodes:
                dist = self.get_distance_between_nodes(nodeA, nodeB)
                if dist > max_dist:
                    max_dist = dist
                    o_a = nodeA
                    o_b = nodeB

        return max_dist
                
    def _generate_zones_nodes(self, max_tries=10):
        # Really hacky approach but should work
        # Randomly select max_tries nr of selections and pick the one with the highest min distance

        def _randomly_select_zones(number_to_select):
            return random.sample(self.nodes, number_to_select)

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
  
    def _generate_zones(self):
        new_zone_nodes = {}

        # add zones to selected nodes and their links
        for node_zone, zone_id in zip(self.zones_nodes, range(len(self.zones_nodes))):
            # Use zone generator
            new_zone = self.zone_generator.create_zone(Visum=Visum, zone_id=zone_id + 1,
                                                       x_coord=node_zone.AttValue("XCOORD") + self.zone_offset_x,
                                                       y_coord=node_zone.AttValue("YCOORD") + self.zone_offset_y,
                                                       connected_node=node_zone)

            self.zones.append(new_zone)
            new_zone_nodes[str(new_zone)] = node_zone

        self.zones_nodes = new_zone_nodes

    def get_ranked_neighbours(self, node):
        dists = []
        for nodeB in self.nodes:
            if nodeB != node:
                dist = self.get_distance_between_nodes(node, nodeB)
                dists.append((nodeB, dist))
        
        dists = sorted(dists, key=lambda tup: tup[1], reverse=False)
        return dists

    def _get_distances_of_group_to_node(self, group, node):
        dists = []
        for nodeT in group:
            dist = self.get_distance_between_nodes(nodeT, node)
            dists.append((nodeT, dist))

        dists = sorted(dists, key=lambda tup: tup[1], reverse=False)
        return dists

    def _get_distances_of_group_to_closest_from_other_group(self, groupA, groupB):
        
        dists = {}
        for nodeA in groupA:
            dists[str(nodeA)] = []

        for nodeA in groupA:
            dist = self._get_distances_of_group_to_node(groupB, nodeA)
            dists[str(nodeA)].append((dist[0][0], dist[0][1]))

        # find least for each node
        for nodeA in groupA:
            dists[str(nodeA)] = sorted(dists[str(nodeA)], key=lambda tup: tup[1], reverse=False)
            dists[str(nodeA)] = dists[str(nodeA)][0][1]
        
        # order overall
        distsL = [(node, dists[str(node)]) for node in groupA]
        distsL = sorted(distsL, key=lambda tup: tup[1], reverse=False)

        return distsL

    def link_exists_between_two_nodes(self, fromNode, toNode):

        fromNodeId = fromNode.AttValue("NO")
        toNodeId = toNode.AttValue("NO")

        for link in self.links:
            if int(link.AttValue("FROMNODENO")) == fromNodeId and int(link.AttValue("TONODENO")) == toNodeId:
                return True
        return False

    def create_route_between_zones(self, node_of_zoneA, node_of_zoneB, neighbours_to_consider, link_type,
                                   more_varied_routes):

        nodes_in_route = []

        def create_next_link(currentNode):

            # First find and rank neighbours based on their distance
            nodes_in_route.append(currentNode)
            neighbours = self.get_ranked_neighbours(currentNode)
            neighbours = [n for n in neighbours if n[0] not in nodes_in_route]
            neighbours = neighbours[:neighbours_to_consider]
            neighbours = [n[0] for n in neighbours]
            
            # Next generate possible target nodes
            target_nodes = None

            if more_varied_routes == True and node_of_zoneB in self.nodes_connected:
                # If node of zone b already connected then try to connect as quickly as possible to the network
                target_nodes = self.nodes_connected.copy()
                target_nodes = [n for n in target_nodes if n not in nodes_in_route]
                target_nodes.append(node_of_zoneB)
            else:
                # Else only focus on connecting to zone B
                target_nodes = [node_of_zoneB]

            # Select best neighbour node
            neighbours2 = self._get_distances_of_group_to_closest_from_other_group(neighbours, target_nodes)

            if not neighbours2:
                # If we've gone through all nodes available (which happens sometimes)
                return None
            else:
                # If we still have a neighbour
                new_neighbour_node = neighbours2[0][0]

                # Create link
                if self.link_exists_between_two_nodes(currentNode, new_neighbour_node) == False and \
                        self.link_exists_between_two_nodes(new_neighbour_node, currentNode) == False:

                    new_link = Visum.Net.AddLink(self.link_id, currentNode, new_neighbour_node, link_type)
                    self.link_id += 1
                    self.nodes_connected.append(new_neighbour_node)
                    self.links.append(new_link)

                return new_neighbour_node
        
        # optimize starting point to be from closest from existing network if zone A connected and B not yet
        starting_node = None
        if node_of_zoneA in self.nodes_connected and node_of_zoneA not in self.nodes_connected:
            close_nodes = self._get_distances_of_group_to_node(self.nodes_connected, node_of_zoneB)
            starting_node = close_nodes[0][0]
        else:
            starting_node = node_of_zoneA

        if starting_node not in self.nodes_connected:
            self.nodes_connected.append(starting_node)

        # Create links until we reach the destination
        next_node = create_next_link(starting_node)
        
        while next_node != node_of_zoneB:
            next_node = create_next_link(next_node)

            # In case of going through all nodes (which happens for small networks), break
            if next_node is None:
                break
    
    def _select_random_zone_based_on_prio(self):
        zones_prio = [(zone, self.zone_generator.get_zone_prio(zone)) for zone in self.zones]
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

    def _create_main_routes(self):
        
        neighbours_to_consider = self.route_n_neighbours
        
        # Create zones priority and order from highest to lowest
        zones_prio = [(zone, self.zone_generator.get_zone_prio(zone)) for zone in self.zones]
        zones_prio = sorted(zones_prio, key=lambda tup: tup[1], reverse=True)

        # Generate distribution from priorioty
        zones_prio_dist = [t[1] for t in zones_prio]
        zones_prio_dist_sum = sum(zones_prio_dist)
        zones_prio_dist = [t / zones_prio_dist_sum for t in zones_prio_dist]
        for i in range(1, len(zones_prio_dist)):
            zones_prio_dist[i] = zones_prio_dist[i] + zones_prio_dist[i - 1]
        
        # Randomly generate routes based on distribution
        while len(self.zones_connected) < len(zones_prio):
            
            # TODO: refactor this code
            # Select source zone
            ran1 = random.random()
            zoneAIdx = None
            for idx2 in range(len(zones_prio)):
                if idx2 == 0 and ran1 < zones_prio_dist[0]:
                    zoneAIdx = 0
                    break

                if ran1 < zones_prio_dist[idx2]:
                    zoneAIdx = idx2
                    break

            # Select destination zone
            ran2 = random.random()
            zoneBIdx = None
            for idx2 in range(len(zones_prio)):
                if idx2 == 0 and ran2 < zones_prio_dist[0]:
                    zoneBIdx = 0
                    break

                if ran2 < zones_prio_dist[idx2]:
                    zoneBIdx = idx2
                    break
            
            # Create route
            zoneA = zones_prio[zoneAIdx][0]
            zoneB = zones_prio[zoneBIdx][0]
            zoneAnode = self.zones_nodes[str(zones_prio[zoneAIdx][0])]
            zoneBnode = self.zones_nodes[str(zones_prio[zoneBIdx][0])]
            
            # check which routes already exist
            if zoneA != zoneB and (zoneA, zoneB) not in self.zones_connected and (zoneB, zoneA) not in self.zones_connected:
                self.create_route_between_zones(zoneAnode, zoneBnode, neighbours_to_consider=neighbours_to_consider,
                                                link_type=self.link_type_major,
                                                more_varied_routes=self.route_more_varied)

                self.zones_connected.append((zoneA, zoneB))
        
        # Connect zones which aren't connected
        for zoneIdx in range(len(zones_prio)):
            zone = zones_prio[zoneIdx][0]

            # Check if already connected
            connected = False
            for zoneA, zoneB in self.zones_connected:
                if zone == zoneA or zone == zoneB:
                    connected = True
                    break
            
            # Connect if not already connected
            if connected == False:
                # Pick target zone
                possible_zones = list(range(len(self.zones)))
                possible_zones.remove(zoneIdx)
                targetIdx = random.choice(possible_zones)
                
                zoneA = zone
                zoneB = zones_prio[targetIdx][0]
                zoneAnode = self.zones_nodes[str(zoneA)]
                zoneBnode = self.zones_nodes[str(zoneB)]

                self.create_route_between_zones(zoneAnode, zoneBnode, neighbours_to_consider=neighbours_to_consider,
                                                link_type=self.link_type_minor, more_varied_routes=True)

                self.zones_connected.append((zoneB, zoneB))

    def _create_side_routes(self, max_dist_radius=0.2):

        # create minor routes in between as well
        radius = self.get_network_radius()

        for idx in range(round(self.minor_roads_to_nodes_ratio * len(self.nodes))):

            # Select two random nodes and create route between them
            nodeA = random.choice(self.nodes_connected)
            nodeB = random.choice(self.nodes_connected)

            # check max distance, so that connecting nodes max 0.35 of radius
            dist = self.get_distance_between_nodes(nodeA, nodeB)

            if dist < max_dist_radius * radius:
                self.create_route_between_zones(nodeA, nodeB,  self.route_n_neighbours,
                                                link_type=self.link_type_minor, more_varied_routes=True)

    def _create_side_routes_non_connected(self, max_dist_radius=0.35):

        # create minor routes in between as well
        radius = self.get_network_radius()

        for idx in range(round(self.minor_non_connected_roads_to_nodes_ratio * len(self.nodes))):

            # Select two random nodes and create route between them
            isolated_nodes = [x for x in self.nodes if x not in self.nodes_connected]

            if len(isolated_nodes) > 0:
                nodeA = random.choice(isolated_nodes)
                nodeB = random.choice(self.nodes_connected)

                # check max distance, so that connecting nodes max 0.35 of radius
                dist = self.get_distance_between_nodes(nodeA, nodeB)

                if dist < max_dist_radius * radius:
                    self.create_route_between_zones(nodeA, nodeB, self.route_n_neighbours,
                                                    link_type=self.link_type_minor, more_varied_routes=False)

    def _delete_nodes_without_links(self, max_dist_radius=0.05):

        # remove isolated nodes
        # isolated_nodes = list(Visum.Net.Nodes.GetFilteredSet("[NUMLINKS] = 0").GetAll)

        isolated_nodes = [x for x in self.nodes if x not in self.nodes_connected]

        for node in isolated_nodes:

            # TODO: instead try linking to next connected node if within some radius
            dist = self._get_distances_of_group_to_node(self.nodes_connected, node)

            closest_node, closest_dist = dist[0]

            # TODO: get closest connected node
            if closest_dist <= self.get_network_radius() * max_dist_radius:

                # TODO: connect if within radius
                new_link = Visum.Net.AddLink(self.link_id, node, closest_node, self.link_type_minor)
                self.link_id += 1
                self.nodes_connected.append(closest_node)
                self.links.append(new_link)

            else:
                Visum.Net.RemoveNode(node)
                if node in self.nodes:
                    self.nodes.remove(node)

    def _split_links(self):
        # Takes roughly 2 seconds max for large networks
        # Set env vars correctly
        self.node_id = max([x.AttValue("NO") for x in self.nodes])

        def split_link_middle(link):

            new_coord_x = link.GetXCoordAtRelPos(0.5)
            new_coord_y = link.GetYCoordAtRelPos(0.5)

            link.SplitAtPosition(new_coord_x, new_coord_y)

            # manage deleting old links from local storage and updating numbers
            self.links.remove(link)
            self.link_id += 1
            self.node_id += 1
            new_node = Visum.Net.Nodes.ItemByKey(self.node_id)

            from_node_1 = link.AttValue("FROMNODENO")
            from_node_2 = link.AttValue("TONODENO")
            to_node_1 = new_node.AttValue("NO")

            new_link_1 = Visum.Net.Links.ItemByKey(from_node_1, to_node_1)
            self.links.append(new_link_1)
            new_link_3 = Visum.Net.Links.ItemByKey(from_node_2, to_node_1)
            self.links.append(new_link_3)

            new_node_x = new_node.AttValue("XCOORD")
            new_node_y = new_node.AttValue("YCOORD")

            self.nodes.append(new_node)
            self.nodes_connected.append(new_node)
            self.nodes_coordinates[str(new_node)] = np.asarray([new_node_x, new_node_y])

        # get links by length and sort
        link_lengths = [(link.AttValue("LENGTH"), link) for link in self.links]
        link_lengths = sorted(link_lengths, key=lambda tup: tup[0], reverse=True)

        # split starting with the longest until enough nodes
        iteration = 0
        true_iteration = 0
        while iteration < len(link_lengths) and true_iteration < 2:

            # manage if enough nodes
            if len(self.nodes) >= self.nr_nodes:
                return

            # split
            split_link_middle(link_lengths[iteration][1])

            #  manage iteration
            iteration += 1

            # reshuffle if at the end at still not enough
            if iteration >= len(link_lengths) and len(self.nodes) < self.nr_nodes:
                link_lengths = [(link.AttValue("LENGTH"), link) for link in self.links]
                link_lengths = sorted(link_lengths, key=lambda tup: tup[0], reverse=False)
                iteration = 0
                true_iteration += 1

    def _create_stops(self):

        # Create a stop at each zone node

        for idx, zone in zip(range(len(self.zones_nodes)), self.zones):
            
            node = self.zones_nodes[str(zone)]
            node_id = int(node.AttValue("NO"))  # TODO: is dic not list!
            stop_idx = len(self.stops) + 1
            stop_area_idx = len(self.stop_areas) + 1
            stop_point_idx = len(self.stop_points) + 1

            new_stop = Visum.Net.AddStop(stop_idx)
            new_stop_area = Visum.Net.AddStopArea( stop_area_idx, new_stop, node)
            new_stop_point = Visum.Net.AddStopPointOnNode( stop_point_idx, new_stop_area, node)

            self.stops.append(new_stop)
            self.stop_areas.append(new_stop_area)
            self.stop_points.append(new_stop_point)

            self.zone_stop_points[str(zone)] = new_stop_point

    def _get_node_by_id(self, id):
        id = int(id)
        return Visum.Net.Nodes.ItemByKey(id)

    def _create_bus_lines(self):
        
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
        nr_bus_lines_to_make = round(self.nr_buslines_per_zone * len(self.zones))

        for idx in range(nr_bus_lines_to_make):

            new_line = Visum.Net.AddLine("bus line " + str(idx + 1), "B")

            # Bus routes, create forward and backward in one go

            # select randomly two zones based on their priority and their stop point
            zoneA = self._select_random_zone_based_on_prio()
            zoneB = self._select_random_zone_based_on_prio()
            
            if zoneA == zoneB or (zoneA, zoneB) in self.zones_connected_buslines or (zoneB, zoneA) in self.zones_connected_buslines:
                continue

            stoppoint1 = self.zone_stop_points[str(zoneA)]
            stoppoint2 = self.zone_stop_points[str(zoneB)]
            
            # Create routes

            # Get shortest route manually (as VISUM doesn't work correctly here)
            Visum.Analysis.RouteSearchPrT.Clear()
            new_routetest = Visum.CreateNetElements()
            new_routetest.Add(self._get_node_by_id(stoppoint1.AttValue("NodeNo")))
            new_routetest.Add(self._get_node_by_id(stoppoint2.AttValue("NodeNo")))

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


# Generate network
gen_init_time = time.time()

generator = GenerateNetwork(nr_nodes_min=config["nr_nodes"], nr_nodes_max=config["nr_nodes"], seed=config["seed"])
generator.generate_network()

total_gen_time = time.time() - gen_init_time


# Execute four step model

init_time_4sm = time.time()

# TODO: check that bus traffic is influenced by car traffic (?)
# Run 4SM
try:
    Visum.Procedures.Execute()
    total_time_4sm = time.time() - init_time_4sm
except Exception as e:
    print(str(current_run_index) + " " + str(e))

# Save VISUM file
dataset_path_absolute = os.path.abspath(dataset_path)
path_to_save = dataset_path_absolute + "\\generated_visum\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".VER"
Visum.SaveVersion(path_to_save)

# Save network data to a json file
saver = NetworkSaver()
path_to_save_json = dataset_path + "generated_json/" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".json"
saver.save(generator.headway_secs, path_to_save_json, Visum, generator=generator, verbose=False)


# Quit VISUM
del generator
del saver
del Visum


# Timing
total_time = time.time() - init_time

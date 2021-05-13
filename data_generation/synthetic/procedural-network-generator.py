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
Visum.LoadVersion("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\basic-canvas.VER")
total_visum_time = time.time() - visum_init_time


class GenerateNetwork:

    def __init__(self, nr_nodes_min=50, nr_nodes_max=80, node_to_zone_ratio=0.1, node_generation_range=4000.0, zone_offset_x=100.0, 
                 zone_offset_y=0.0, max_population=1000, max_work=1000, nr_buslines_per_zone=1, headway_secs=1200.0, route_n_neighbours=7, route_more_varied=False):

    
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

        # Route search data
        self.route_n_neighbours = route_n_neighbours
        self.route_more_varied = route_more_varied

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
        self._delete_nodes_without_links()

        self._create_stops()
        self._create_bus_lines()
    
    def _generate_nodes(self):
        for i in range(self.nr_nodes):
            xcoord = self.base_x_coord + random.uniform(-self.node_generation_range, self.node_generation_range)
            ycoord = self.base_y_coord + random.uniform(-self.node_generation_range, self.node_generation_range)
            new_node = Visum.Net.AddNode(i + 1, XCoord=xcoord, YCoord=ycoord)
            self.nodes.append(new_node)
            self.nodes_coordinates[str(new_node)] = np.asarray([xcoord, ycoord])

        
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
            new_zone = Visum.Net.AddZone(zone_id + 1)
            new_zone.SetAttValue("NAME", "zone " + str(zone_id + 1))
            new_zone.SetAttValue("XCOORD", str(node_zone.AttValue("XCOORD") + self.zone_offset_x))
            new_zone.SetAttValue("YCOORD", str(node_zone.AttValue("YCOORD") + self.zone_offset_y))
            Visum.Net.AddConnector(new_zone, node_zone)
            self.zones.append(new_zone)
            new_zone_nodes[str(new_zone)] = node_zone
        
        self.zones_nodes = new_zone_nodes

        # TODO: add more procedural attributes
        for zone in self.zones:
            new_population = random.randint(0, self.max_population)
            new_work = random.randint(0, self.max_work)
            zone.SetAttValue("WORK", new_work)
            zone.SetAttValue("POPULATION", new_population)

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

    def create_route_between_zones(self, node_of_zoneA, node_of_zoneB, neighbours_to_consider):
        
        more_varied_routes = self.route_more_varied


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
            neighbours = self._get_distances_of_group_to_closest_from_other_group(neighbours, target_nodes)
            new_neighbour_node = neighbours[0][0]
            
            # Create link
            if self.link_exists_between_two_nodes(currentNode, new_neighbour_node) == False and self.link_exists_between_two_nodes(new_neighbour_node, currentNode) == False:

                new_link = Visum.Net.AddLink(self.link_id, currentNode, new_neighbour_node, 1)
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
    
    def _select_random_zone_based_on_prio(self):
        zones_prio = [(zone, zone.AttValue("WORK") + zone.AttValue("POPULATION")) for zone in self.zones]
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
        # TODO: create more prio options    
        zones_prio = [(zone, zone.AttValue("WORK") + zone.AttValue("POPULATION")) for zone in self.zones]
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
                self.create_route_between_zones(zoneAnode, zoneBnode, neighbours_to_consider=neighbours_to_consider)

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

                self.create_route_between_zones(zoneAnode, zoneBnode, neighbours_to_consider=neighbours_to_consider)

                self.zones_connected.append((zoneB, zoneB))

    def _delete_nodes_without_links(self):

        # remove isolated nodes
        isolated_nodes = list(Visum.Net.Nodes.GetFilteredSet("[NUMLINKS] = 0").GetAll)

        for node in isolated_nodes:
            Visum.Net.RemoveNode(node)
            if node in self.nodes:
                self.nodes.remove(node)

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
#path_to_current_runner = 'D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\current_run.json'
#path_to_configs = "/synthetic/datasets/linear_node_15_80/gen-config-linear-nodes-15-80.json"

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

generator = GenerateNetwork(nr_nodes_min=config["nr_nodes"], nr_nodes_max=config["nr_nodes"])
generator.generate_network()

total_gen_time = time.time() - gen_init_time



# Execute four step model

init_time_4sm = time.time()

# TODO: check that bus traffic is influenced by car traffic (?)
Visum.Procedures.Execute()

total_time_4sm = time.time() - init_time_4sm


# Save VISUM file
#path_to_save = "D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\generated_visum\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".VER"
dataset_path_absolute = os.path.abspath(dataset_path)
path_to_save = dataset_path_absolute + "\\generated_visum\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".VER"
Visum.SaveVersion(path_to_save)


# Save network data to a json file

class NetworkSaver:

    def save(self, generator, path_to_save_json):
        
        network_dic = {}

        # TODO: Save VISUM hyperparameters

        # add in all nodes
        network_dic["nodes"] = {}
        node_values = list(Visum.Net.Nodes.GetMultipleAttributes(['NO','XCOORD','YCOORD','NUMLINKS']))

        for node_id, node_xcoord, node_ycoord, node_numlinks in node_values:
            network_dic["nodes"][int(node_id)] = {}
            network_dic["nodes"][int(node_id)]["x_coord"] = node_xcoord
            network_dic["nodes"][int(node_id)]["y_coord"] = node_ycoord
            network_dic["nodes"][int(node_id)]["num_links"] = node_numlinks
            network_dic["nodes"][int(node_id)]["pax_board"] = {}
            network_dic["nodes"][int(node_id)]["pax_alight"] = {}

        # save zones
        network_dic["zones"] = {}
        zone_values = list(Visum.Net.Zones.GetMultipleAttributes(['NO','POPULATION','WORK']))
        for zone_id, zone_pop, zone_work in zone_values:
            network_dic["zones"][int(zone_id)] = {}
            network_dic["zones"][int(zone_id)]["connected_nodes"] = []
            network_dic["zones"][int(zone_id)]["population"] = zone_pop
            network_dic["zones"][int(zone_id)]["work"] = zone_work
            
        # save connectors
        connector_values = list(Visum.Net.Connectors.GetMultipleAttributes(['ZONENO','NODENO']))
        for zone_id, node_id in connector_values:
            if int(node_id) not in network_dic["zones"][int(zone_id)]["connected_nodes"]:
                network_dic["zones"][int(zone_id)]["connected_nodes"].append(int(node_id))

        # save stops
        stop_values = list(Visum.Net.StopPoints.GetMultipleAttributes(['NO','NODENO', 'NUMLINES', 'PASSBOARD(AP)', 'PASSALIGHT(AP)', 'PASSORIGIN(AP)', 'PASSDESTINATION(AP)', 'PASSTRANSTOTAL(AP)']))
        network_dic["stops"] = {}
        for stop_id, node_id, num_lines, pass_board, pass_alight, pass_origin, pass_destination, pass_trans_total in stop_values:
            network_dic["stops"][int(stop_id)] = {}
            network_dic["stops"][int(stop_id)]["node"] = int(node_id)
            network_dic["stops"][int(stop_id)]["num_lines"] = num_lines
            network_dic["stops"][int(stop_id)]["pax_boarding"] = pass_board
            network_dic["stops"][int(stop_id)]["pax_alighting"] = pass_alight
            network_dic["stops"][int(stop_id)]["pax_origin"] = pass_origin
            network_dic["stops"][int(stop_id)]["pax_destination"] = pass_destination
            network_dic["stops"][int(stop_id)]["pax_trans_total"] = pass_trans_total
            

        # Save links
        link_values = list(Visum.Net.Links.GetMultipleAttributes(['NO', 'FROMNODENO', 'TONODENO', 'TYPENO', 'LENGTH', 'NUMLANES', 'CAPPRT', 'V0PRT', 'VOLVEHPRT(AP)', 'VOLPERSPUT(AP)', 
                                                                        'VOLPERSWITHOUTWALKPUT(AP)', 'VCUR_PRTSYS(C)', 'T0_PRTSYS(C)', 'TCUR_PRTSYS(C)', 'T_PUTSYS(B)', 'T_PUTSYS(W)', 'ISFORWARD']))
        network_dic["links"] = {}
        for link_id, origin_node_id, destination_node_id, link_type, link_length, link_numlanes, link_prt_capacity, link_prt_v0, link_prt_volume, link_put_volume, link_put_volume_without_walk, link_prt_vcur, link_prt_t0, like_prt_tcur, link_put_tcur_bus, link_put_tcur_walk, isforward  in link_values:
            
            forward = "forward" if isforward > 0.7 else "backward"  # Forward is measured as a float (0 = False, 1 = True)
            
            if int(link_id) not in network_dic["links"].keys():
                network_dic["links"][int(link_id)] = {}
            
            network_dic["links"][int(link_id)][str(forward)] = {}

            network_dic["links"][int(link_id)][str(forward)]["bus_line"] = False
            network_dic["links"][int(link_id)][str(forward)]["headway"] = 0

            network_dic["links"][int(link_id)][str(forward)]["origin_node_id"] = origin_node_id
            network_dic["links"][int(link_id)][str(forward)]["destination_node_id"] = destination_node_id
            network_dic["links"][int(link_id)][str(forward)]["link_type"] = link_type
            network_dic["links"][int(link_id)][str(forward)]["link_length"] = link_length
            network_dic["links"][int(link_id)][str(forward)]["link_numlanes"] = link_numlanes
            network_dic["links"][int(link_id)][str(forward)]["link_prt_capacity"] = link_prt_capacity
            network_dic["links"][int(link_id)][str(forward)]["link_prt_v0"] = link_prt_v0
            network_dic["links"][int(link_id)][str(forward)]["link_prt_volume"] = link_prt_volume
            network_dic["links"][int(link_id)][str(forward)]["link_put_volume"] = link_put_volume
            network_dic["links"][int(link_id)][str(forward)]["link_put_volume_without_walk"] = link_put_volume_without_walk
            network_dic["links"][int(link_id)][str(forward)]["link_prt_vcur"] = link_prt_vcur
            network_dic["links"][int(link_id)][str(forward)]["link_prt_t0"] = link_prt_t0
            network_dic["links"][int(link_id)][str(forward)]["like_prt_tcur"] = like_prt_tcur
            network_dic["links"][int(link_id)][str(forward)]["link_put_tcur_bus"] = link_put_tcur_bus
            network_dic["links"][int(link_id)][str(forward)]["link_put_tcur_walk"] = link_put_tcur_walk


        # Save bus lines
        lines_all = list(Visum.Net.LineRoutes.GetAll)
        network_dic["bus_lines"] = {}
        for lineroute in lines_all:

            line_id = lineroute.AttValue("NAME")
            linerouteitems = list(lineroute.LineRouteItems.GetAll)


            network_dic["bus_lines"][line_id] = {}
            network_dic["bus_lines"][line_id]["p_trips_unlinked"] = lineroute.AttValue("PTRIPSUNLINKED(AP)")
            network_dic["bus_lines"][line_id]["link_run_time"] = lineroute.AttValue("LINKRUNTIME")
            network_dic["bus_lines"][line_id]["length"] = lineroute.AttValue("LENGTH")
            network_dic["bus_lines"][line_id]["nodes"] = []
            network_dic["bus_lines"][line_id]["links"] = []


            for route_item in linerouteitems:
                outlink_id = route_item.AttValue("OUTLINK\\NO")
                inlink_id = route_item.AttValue("OUTLINK\\NO")
                node_id = route_item.AttValue("NODENO")

                # First add to existing link data
                for dir in ["forward", "backward"]:
                    if outlink_id is not None:
                        network_dic["links"][int(outlink_id)][dir]["bus_line"] = True         
                        network_dic["links"][int(outlink_id)][dir]["headway"] = generator.headway_secs

                    if inlink_id is not None:
                        network_dic["links"][int(inlink_id)][dir]["headway"] = generator.headway_secs
                        network_dic["links"][int(inlink_id)][dir]["bus_line"] = True

                # Add extra part for buslines
                
                # Links
                if outlink_id is not None:
                    network_dic["bus_lines"][line_id]["links"].append(int(outlink_id))
                
                # Nodes
                network_dic["bus_lines"][line_id]["nodes"].append(node_id)
                network_dic["nodes"][node_id]["pax_board"][line_id] = route_item.AttValue("PASSBOARD(AP)")
                network_dic["nodes"][node_id]["pax_alight"][line_id] = route_item.AttValue("PASSALIGHT(AP)")



        # Save file
        #path_to_save_json = "D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\generated_json\\" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".json"
        with open(path_to_save_json, 'w') as outfile:
            json.dump(network_dic, outfile, indent=4)


saver = NetworkSaver()
path_to_save_json = dataset_path + "generated_json/" + str(current_run_index) + "_" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + ".json"
saver.save(generator, path_to_save_json)


# Quit VISUM
del generator
del saver
del Visum


# Timing
total_time = time.time() - init_time

# raise Exception("Total time: " + str(total_time) + ", total visum loading time: " + str(total_visum_time)  + ", total generator time: " + str(total_gen_time) + ", total 4SM time: " + str(total_time_4sm))

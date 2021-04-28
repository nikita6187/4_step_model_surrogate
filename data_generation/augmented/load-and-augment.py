import platform
import win32com.client as com
import os
import random
import numpy as np
import math
import datetime
import csv


# Timing
init_time = datetime.datetime.now()

# Load VISUM
Visum = com.Dispatch("Visum.Visum.210")

# Load default network
# TODO: add in different file here
Visum.LoadVersion("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\basic-canvas.VER")




class LoadTNTPNetwork:

    def __init__(self):
        self.nodes = []
        self.nodes_ids = []
        self.links = []
        self.links_ids = []

    def load_nodes(self, path_to_file, max_nr_to_make=500):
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
                x_coord = row[1]
                y_coord = row[2]

                new_node = Visum.Net.AddNode(node_id, XCoord=x_coord, YCoord=y_coord)
                self.nodes.append(new_node)
                self.nodes_ids.append(node_id)
    
    def load_links(self, path_to_file, max_nr_to_make=1500):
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
                
                #raise Exception(row)
                # Parse as new node
                link_id = row[1]
                node_start = row[2]
                node_end = row[3]
                capacity = row[4]
                
                # TODO: other values often have weird values in data
                
                # check if node id already there
                #if node_end in self.nodes_ids or node_start in self.nodes_ids:
                #    raise Exception(str(node_end) + " " + str(self.nodes_ids) + " " + str(node_start))

                # Create new link if node id already there
                if node_end in self.nodes_ids and node_start in self.nodes_ids:
                    new_link = Visum.Net.AddLink(link_id, node_start, node_end, 1)
                    new_link.SetAttValue("CAPPRT", capacity)
                    self.links.append(new_link)
                    row_id += 1




# TODO: error as hitting 500 nodes for license
# TODO: error as hitting 1500 links for license


loader = LoadTNTPNetwork()

loader.load_nodes("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\Transportation Networks\\chicago-regional\\ChicagoRegional_node.tntp")
loader.load_links("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\Transportation Networks\\chicago-regional\\ChicagoRegional_net.tntp")





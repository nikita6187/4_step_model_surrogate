import platform
import os
import random
import time
import json


# Hyperparameters

nr_of_runs = 10000  # Total number of runs, TODO: set to correct value
min_nr_nodes = 15  #  Min nr of nodes to make
max_nr_nodes = 80  # Max nr of nodes to make


# Assume linear distribution between min and max nr of nodes to make

save_dic = {}

for i in range(nr_of_runs):
        
        nr_nodes = (max_nr_nodes - min_nr_nodes) * (i / nr_of_runs) + min_nr_nodes
        nr_nodes = int(nr_nodes)

        save_dic[i] = {"nr_nodes" : nr_nodes, "seed": random.randint(1, 100000000)}



# Save dic
with open('datasets/linear_node_15_80_10k/gen-config-linear-nodes-15-80-10k.json', 'w') as outfile:
    json.dump(save_dic, outfile, indent=4)








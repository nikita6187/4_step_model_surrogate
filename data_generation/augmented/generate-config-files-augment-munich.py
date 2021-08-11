import platform
import os
import time
import json
import random


# Hyperparameters

nr_of_runs = 10000  # Total number of runs, TODO: set to correct value
min_nr_nodes = 15  #  Min nr of nodes to make
max_nr_nodes = 80  # Max nr of nodes to make

base_path = "D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\augmented\\Transportation Networks\\munich\\"
net_path = base_path + "munich_links.pkl"
node_path = base_path + "munich_nodes.pkl"
zone_path = base_path
nx_path = base_path + "munich_networkx.pkl"

# Assume linear distribution between min and max nr of nodes to make

save_dic = {}

link_mapping = {
    1: 1,
    2: 2,
}

for i in range(nr_of_runs):
        
        nr_nodes = (max_nr_nodes - min_nr_nodes) * (i / nr_of_runs) + min_nr_nodes
        nr_nodes = int(nr_nodes)

        save_dic[i] = {"nr_nodes": nr_nodes,
                       "node_path": node_path,
                       "net_path": net_path,
                       "zone_path": zone_path,
                       "coordinate_scaling": 0.3,
                       "link_mapping" : link_mapping,
                       "seed": random.randint(1, 100000000),
                       "xml_loader": True,
                       "networkx_path": nx_path,
                       }


# Save dic
with open('datasets/linear_node_15_80_munich_10k/gen-config-linear-nodes-15-80-munich-10k.json', 'w') as outfile:
    json.dump(save_dic, outfile, indent=4)




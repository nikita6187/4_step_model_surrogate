import xml.etree.ElementTree as ET
import time
import pickle


def RepresentsInt(s):
    try:
        int(s)
        return True
    except ValueError:
        return False


init_time = time.time()

# Parse Munich network light
with open('Transportation Networks/munich/studyNetworkLight.xml', 'rt') as f:
    tree = ET.parse(f)
    network_root = tree.getroot()


print("here")

# Parse nodes
node_root = network_root[0]

coordinate_scaling = 2

nodes_old = {}

for node_child in node_root:
    new_node_id = node_child.get('id')
    new_node_x = float(node_child.get('x')) * coordinate_scaling
    new_node_y = float(node_child.get('y')) * coordinate_scaling

    new_node = {'id': int(new_node_id), 'x_coord': new_node_x, 'y_coord': new_node_y, 'outgoing_link_ids': [],
                'incoming_link_ids': []}

    nodes_old[int(new_node_id)] = new_node


# Update node values, as they're too large for VISUM
new_node_mapping = {}
new_id_run = 1
nodes = {}

for node_id in nodes_old.keys():
    new_node_mapping[node_id] = new_id_run

    old_node_stuff = nodes_old[node_id].copy()
    old_node_stuff['id'] = new_node_mapping[node_id]

    nodes[new_id_run] = old_node_stuff
    new_id_run += 1


# Parse links
link_root = network_root[1]

links = {}


for link_child in link_root:
    new_link_id = link_child.get("id")
    new_link_from_node_id = link_child.get("from")
    new_link_to_node_id = link_child.get("to")
    new_link_speed = float(link_child.get("freespeed")) * 3.6
    new_link_capacity = link_child.get("capacity")

    if RepresentsInt(new_link_id):
        # TODO: set raw type
        new_raw_type = 2 if float(new_link_capacity) <= 500 else 1

        new_link = {'id': int(new_link_id), 'node_start': new_node_mapping[int(new_link_from_node_id)],
                    'node_end': new_node_mapping[int(new_link_to_node_id)],
                    'capacity': new_link_capacity, 'raw_type': new_raw_type}

        links[int(new_link_id)] = new_link
        nodes[new_node_mapping[int(new_link_from_node_id)]]["outgoing_link_ids"].append(int(new_link_id))
        nodes[new_node_mapping[int(new_link_to_node_id)]]["incoming_link_ids"].append(int(new_link_id))


print("Total time needed: " + str(time.time() - init_time))


# Save as dics

with open('Transportation Networks/munich/munich_nodes.pkl', 'wb') as handle:
    pickle.dump(nodes, handle, protocol=pickle.HIGHEST_PROTOCOL)

with open('Transportation Networks/munich/munich_links.pkl', 'wb') as handle:
    pickle.dump(links, handle, protocol=pickle.HIGHEST_PROTOCOL)



# Try loading
init_time_load = time.time()

with open('Transportation Networks/munich/munich_nodes.pkl', 'rb') as handle:
    t1 = pickle.load(handle)

with open('Transportation Networks/munich/munich_links.pkl', 'rb') as handle:
    t2 = pickle.load(handle)

print("Loading time: " + str(time.time() - init_time_load))


graph_time = time.time()
import networkx as nx
G = nx.DiGraph()

G.add_nodes_from(list(nodes.keys()))

for edge_id in links.keys():
    new_edge_id = (links[edge_id]["node_start"], links[edge_id]["node_end"])
    G.add_edge(links[edge_id]["node_start"], links[edge_id]["node_end"], internal_id=edge_id)

with open('Transportation Networks/munich/munich_networkx.pkl', 'wb') as handle:
    pickle.dump(G, handle, protocol=pickle.HIGHEST_PROTOCOL)

print("Graph time: " + str(time.time() - graph_time))

graph_load_time = time.time()

with open('Transportation Networks/munich/munich_networkx.pkl', 'rb') as handle:
    t3 = pickle.load(handle)

print("Graph load time: " + str(time.time() - graph_load_time))





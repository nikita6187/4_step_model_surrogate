# Data Generation
In this folder the data generation code is located as well as various development datasets.

There are two data generation algorithms:
- Augmented data - based on real cities' road networks, with procedural zonal data
- Synthetic data - completely procedurally generated network, based on a custom growth based algorithm


## How to Run Example

### Augmented
To generate a dataset, run the script ```/augmented/datasets/linear_node_16_80_chicago/runner_instance_augment_node_15_80.py```
and follow the instructions in the console. This will create a dataset in both JSON and .VER formats in a subfolder with the start 
date and time.

### Synthetic
To generate a dataset, run the script ```/synthetic/datasets/linear_node_16_80/runner_instance_node_15_80.py```
and follow the instructions in the console. This will create a dataset in both JSON and .VER formats in a subfolder with the start 
date and time.


## How Approaches Work

### Augmented
The algorithm works as follows:

1. Load graph info from `.TNTP` files
2. Select a random start node and add to `edge_nodes`
3. Perform a random step along link from `edge_nodes` and add to network
    - Remove previously taken node from `edge_nodes` 
    - If no steps possible, add existing network nodes to `edge_nodes` and continue from there
    - Repeat until `n` nodes in network
4. Select a `n * node_to_zone_ratio` number of nodes to be zones
    - A simple heuristic algorithm is used where a number of possible zone selections are presented, and the one with highest min distance is selected
5. Create zones
    - Zones to the previously selected nodes are created
    - `Work` and `Population` for each zone unifromly randomly selected between 0 and by default 1000
6. Create 'len(zones) * nr_buslines_per_zone' bus lines
    - By default `nr_buslines_per_zone` is 1
    - Select two zones randomly based on `work + population`
    - Take shortest route between them
7. Save data as `.VER` and `.json` files



### Synthetic

The algorithm works as follows:

1. Create uniform `n` random nodes in with a given size square
2. Select a `n * node_to_zone_ratio` number of nodes to be zones
    - A simple heuristic algorithm is used where a number of possible zone selections are presented, and the one with highest min distance is selected
3. Create zones
    - Zones to the previously selected nodes are created
    - `Work` and `Population` for each zone unifromly randomly selected between 0 and by default 1000
4. Generate routes
    - First, create `len(zones)` amount of routes between zones, by randomly selecting two zones (distribution based on `work + population`)
        - Routing works by selecting a node, then from the closest (by default 7) neighbours, select the one which closest to other zone (based on direct distance)
        - Optionally, try to connect to existing network quicker (by default off as creates weird networks)
    - Next create link all zones which don't have a connected yet to an already connected zone
5. Delete nodes which aren't connect
6. Create 'len(zones) * nr_buslines_per_zone' bus lines
    - By default `nr_buslines_per_zone` is 1
    - Select two zones randomly based on `work + population`
    - Take shortest route between them
7. Save data as `.VER` and `.json` files



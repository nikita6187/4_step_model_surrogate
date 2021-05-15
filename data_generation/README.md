# Data Generation
In this folder the data generation code is located as well as various development datasets.

There are two data generation algorithms:
- Augmented data - based on real cities' road networks, with procedural zonal data
- Synthetic data - completely procedurally generated network, based on a custom growth based algorithm


## How to Run Example

Note: Python 3.7 with appropriate packages needed, as well as a PTV VISUM 2021 Edition (Student/trial version is enough, pro not needed!)

### Augmented
To generate a dataset, run the script ```/augmented/datasets/linear_node_16_80_chicago/runner_instance_augment_node_15_80.py```
and follow the instructions in the console. This will create a dataset in both JSON and .VER formats in a subfolder with the start 
date and time.

Note: you need to download the following repo and put it all into a `/augmented/Transportation Networks/` subfolder: https://github.com/bstabler/TransportationNetworks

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


## Python Call Structure

The approach is the same for both the augmented and synthetic generators, but with different underlying generation scripts.

1. A `runner_instance` script is executed which manages everything for the specific dataset being created, for example `runner_instance_augment_node_15_80.py`
2. This calls the `runner.py` script which manages that the cities are being generated, and keeps track of its progress
3. For each city, the `runner.py` script then calls the specific generation script (either `load-and-augment.py` or `procedural-network-generator.py`)
4. The specific generation script gets passed the appropriate file paths as well as its current iteration step
    - Based on the iteration step, the generator accesses a config file, which tells the city's parameters, such as nr of nodes (see for example `gen-config-linear-nodes-15-80-chicago.json`)
    - The generation script then uses `NetworkSaver` class to save the json file in the appropriate location


## VISUM settings

Generally the VISUM settings are used from the Halle 4-step model example. Details are provided in `/organisation/2. 4SM - Surrogate Model - Input & Output Variables.pptx`.





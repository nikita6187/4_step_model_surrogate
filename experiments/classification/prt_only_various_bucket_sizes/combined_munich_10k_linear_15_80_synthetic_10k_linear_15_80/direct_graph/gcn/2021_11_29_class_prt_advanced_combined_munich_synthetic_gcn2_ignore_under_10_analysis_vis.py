import networkx as nx
import _pickle as cPickle
import numpy as np
import matplotlib.pyplot as plt


with open("/home/nikita/TSE/4_step_model_surrogate/experiments/classification/prt_only_various_bucket_sizes/combined_munich_10k_linear_15_80_synthetic_10k_linear_15_80/direct_graph/gcn/logs/2021_11_29___13_36_45/testset_edge_details.pickle", "rb") as input_file:
    edge_details = cPickle.load(input_file)

# TODO: calculate mae
edge_details = [(np.abs(true - pred), true, pred, det) for true, pred, det in edge_details]


# Link type box plot

link_type_1 = [true for err, true, _, det in edge_details if det['link_type'] == 1.0]
link_type_2 = [true for err, true, _, det in edge_details if det['link_type'] == 2.0]

plt.figure(dpi=500)
plt.title("Target Value vs Link Type on PrT Test Dataset for GCNII")
plt.xlabel('Link Type')
plt.ylabel("Target Value in veh/h for PrT")
plt.boxplot([link_type_1, link_type_2])
plt.show()

# link type vs MAE
link_type_1 = [err for err, _, _, det in edge_details if det['link_type'] == 1.0]
link_type_2 = [err for err, _, _, det in edge_details if det['link_type'] == 2.0]

plt.figure(dpi=500)
plt.title("MAE vs Link Type on PrT Test Dataset for GCNII")
plt.xlabel('Link Type')
plt.ylabel("Test MAE over 10 veh/h for PrT")
plt.boxplot([link_type_1, link_type_2])
plt.show()


# Link length vs MAE
link_length = [[det['link_length'], err] for err, _, _, det in edge_details]
link_length = np.asarray(link_length)

plt.figure(dpi=500)
plt.title("MAE vs Link Length on PrT Test Dataset for GCNII")
plt.xlabel('Link Length')
plt.ylabel("Test MAE over 10 veh/h for PrT")
plt.scatter(link_length[:, 0], link_length[:, 1], s=0.1, c='orange')
plt.show()

# TODO: interesting! negative correlation between link length and MAE


# bus lines vs MAE
bus_line_1 = [err for err, _, _, det in edge_details if det['bus_line'] is True]
bus_line_0 = [err for err, _, _, det in edge_details if det['bus_line'] is False]

plt.figure(dpi=500)
plt.title("MAE vs Bus Line on PrT Test Dataset for GCNII")
plt.xlabel('Bus Line')
plt.ylabel("Test MAE over 10 veh/h for PrT")
plt.boxplot([bus_line_0, bus_line_1])
plt.show()


# forward vs MAE

forward_1 = [err for err, _, _, det in edge_details if det['forward'] == 1]
forward_0 = [err for err, _, _, det in edge_details if det['forward'] == 0]

plt.figure(dpi=500)
plt.title("MAE vs Forward Edge on PrT Test Dataset for GCNII")
plt.xlabel('Forward Edge')
plt.ylabel("Test MAE over 10 veh/h for PrT")
plt.boxplot([forward_0, forward_1])
plt.show()




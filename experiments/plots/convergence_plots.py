import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import json

# Plots the convergence


# first get path
input_path = input("Full path to results_dic.json to visualized")

with open(input_path) as f:
    data = json.load(f)

# if more than one entry, ask for which one
if len(data.keys()) > 2:
    entry_to_use = input("Entry id to visualize")
else:
    entry_to_use = "0"

# extract losses
losses = data[entry_to_use]["scores"]["running_losses"]
if "running_mae" in data[entry_to_use]["scores"].keys():
    score_name = "running_mae"
    score_title = "Mean Absolute Error"
    loss_title = "Mean Squared Error"
else:
    score_name = "running_f1"
    score_title = "F1 Score"
    loss_title = "Cross Entropy"
scores = data[entry_to_use]["scores"][score_name]

# plot
plt.figure(dpi=500)
plt.title("Training Losses over Training Epochs")
plt.xlabel('Epoch')
plt.ylabel("Loss, " + str(loss_title))
plt.plot(losses)
plt.show()

plt.figure(dpi=500)
plt.title("Validation Scores over Training Epochs")
plt.xlabel('Epoch')
plt.ylabel("Validation Score, " + str(score_title))
plt.plot(range(0, 300, 10), scores, color="darkorange")
plt.show()




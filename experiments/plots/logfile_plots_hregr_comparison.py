import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import json
import os


# first get path
input_path = input("Full path to logs folder")


file_paths = []
names = []

for root, dirs, files in os.walk(input_path):
    for name in files:
        if name.endswith("logfile.log"):
            file_paths.append(os.path.join(root, name))
            names.append(os.path.basename(os.path.dirname(os.path.join(root, name))))


# Analysis logic
def analyse_file(file_name):

    with open(file_name) as f:
        all_lines_orig = f.readlines()

    # filter to those that do epoch info
    all_lines = [x for x in all_lines_orig if x[0:5] == "Epoch"]
    percent_lines = [x for x in all_lines_orig if x[0:1] == "%"]
    mae_lines = [x for x in all_lines_orig if x[0:11] == "Current MAE"]

    # extract loss, classification loss and regression loss
    full_loss = [float(x.split(" ")[3].split("\t")[0]) for x in all_lines]
    class_loss = [float(x.split("\t")[1].split("\t")[0].split(" ")[3]) for x in all_lines]
    regr_loss = [float(x.split("\t")[2].split(" ")[3].split("\n")[0]) for x in all_lines]

    # extract % within 10% error
    percent_lines = [float(x.split(":")[1].split("\n")[0]) for x in percent_lines]
    percent_lines_full = [x for x, idx in zip(percent_lines, range(0, len(percent_lines))) if idx % 3 == 0]
    percent_lines_perfect_classification = [x for x, idx in zip(percent_lines, range(0, len(percent_lines))) if idx % 3 == 1]
    percent_lines_non_zero = [x for x, idx in zip(percent_lines, range(0, len(percent_lines))) if idx % 3 == 2]

    # extract MAE
    mae_lines = [float(x.split(" ")[3].split("\n")[0]) for x in mae_lines]

    return full_loss, class_loss, regr_loss, percent_lines_full, percent_lines_perfect_classification, \
           percent_lines_non_zero, mae_lines


# Go through all files and gather data
a_full_losses = []
a_class_losses = []
a_regr_losses = []
a_percent_lines_full = []
a_percent_lines_perfect_classification = []
a_percent_lines_non_zero = []
a_mae_lines = []

for file_path in file_paths:
    full_loss, class_loss, regr_loss, percent_lines_full, percent_lines_perfect_classification, \
        percent_lines_non_zero, mae_lines = analyse_file(file_path)

    a_full_losses.append(full_loss)
    a_class_losses.append(class_loss)
    a_regr_losses.append(regr_loss)
    a_percent_lines_full.append(percent_lines_full)
    a_percent_lines_perfect_classification.append(percent_lines_perfect_classification)
    a_percent_lines_non_zero.append(percent_lines_non_zero)
    a_mae_lines.append(mae_lines)


# plot

def plot(vals, title, xlabel, ylabel, ylim=None):
    # plot
    plt.figure(dpi=500)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if ylim is not None:
        plt.ylim(ylim)
    for loss in vals:
        plt.plot(loss)
    plt.legend(names, fontsize='x-small')
    plt.show()


# Plot full losses
plot(a_full_losses, "Training Full Losses over Training Epochs", "Epoch", "Loss", ylim=(0.0, 1.4))

# Plot Classification losses
plot(a_class_losses, "Training Classification Losses over Training Epochs", "Epoch", "Loss", ylim=(0.0, 1.0))

# Plot regr losses
plot(a_regr_losses, "Training Regression Losses over Training Epochs", "Epoch", "Loss", ylim=(0.0, 0.2))

# Plot percent lines
plot(a_percent_lines_full, "% within 10% error", "Epoch", "% within 10% Error", ylim=(0.0, 1.0))
plot(a_percent_lines_perfect_classification, "% within 10% error, assuming perfect classification", "Epoch", "% within 10% Error", ylim=(0.0, 1.0))
plot(a_percent_lines_non_zero, "% within 10% error for targets >10 veh/h", "Epoch", "% within 10% Error", ylim=(0.0, 1.0))

# Plot MAE
plot(a_mae_lines, "MAE", "Epoch", "MAE", ylim=(0, 250))

# TODO: checkout 2021_09_22, 2021_09_23



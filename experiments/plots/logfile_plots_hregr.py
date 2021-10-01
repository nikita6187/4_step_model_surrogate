import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import json


# first get path
input_path = input("Full path to logfile.log to visualized")


with open(input_path) as f:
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


# plot

# plot
plt.figure(dpi=500)
plt.title("Training Losses over Training Epochs")
plt.xlabel('Epoch')
plt.ylabel("Loss")
plt.ylim(0.0, 1.4)
plt.plot(full_loss)
plt.plot(class_loss)
plt.plot(regr_loss)
plt.legend(["Full Loss", "Classification Loss", "Regression Loss"])
plt.show()


plt.figure(dpi=500)
plt.title("% within 10% Error on Validation Set over Training Epochs")
plt.xlabel('Epoch')
plt.ylabel("% within 10%")
plt.ylim(0.0, 1.0)
plt.plot(percent_lines_full)
plt.plot(percent_lines_perfect_classification)
plt.plot(percent_lines_non_zero)
plt.legend(["Over all", "Assuming perfect classification", "Only where targets >10 veh/h"])
plt.show()


plt.figure(dpi=500)
plt.title("MAE on Validation Set with Targets >10 veh/h over Training Epochs")
plt.xlabel('Epoch')
plt.ylabel("MAE")
plt.ylim(0.0, 250.0)
plt.plot(mae_lines)
plt.show()





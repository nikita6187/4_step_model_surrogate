import matplotlib.pyplot as plt
import json


maes = [176.9, 147.9, 131.1, 129.6, 116.2, 114.8]
times = [443, 916, 949, 980, 2300, 2315]
times = [x/60.0 for x in times]

# plot
plt.figure(dpi=500)
plt.title("Validation MAE vs Training Time")
plt.xlabel('Training Time in Hours')
plt.ylabel("Validation MAE over 10 veh/h for PrT")
plt.plot(times, maes)
plt.show()





import matplotlib.pyplot as plt
import json
from brokenaxes import brokenaxes


maes = [145.4, 136.1, 140.1, 133.0, 129.6, 139.5, 137.8]
buckets = [23, 38, 45, 54, 90, 180, 450]

# plot

plt.figure(dpi=500)
bax = brokenaxes(xlims=((0, 120), (160, 280), (340, 460)), despine=False)
plt.title("Number of Buckets vs MAE\n")
bax.set_xlabel('\nNumber of Buckets')
bax.set_ylabel("Validation MAE over 10 veh/h for PrT")
bax.set_ylim(110, 150)
bax.plot(buckets, maes, c="limegreen")
plt.show()

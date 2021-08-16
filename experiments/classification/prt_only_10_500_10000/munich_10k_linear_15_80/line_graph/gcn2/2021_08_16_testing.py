import json


with open("./logs/2021_08_13___16_57_07/results_dic.json") as json_file:
    data = json.load(json_file)

for key in data.keys():
    if key == "running_index":
        continue

    print("Key " + str(key) + " min loss: " + str(min(data[str(key)]["scores"]["running_losses"])))




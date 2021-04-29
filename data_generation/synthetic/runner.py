import platform
import win32com.client as com
import os
import time
import json


# Load VISUM
Visum = com.Dispatch("Visum.Visum.210")
C = com.constants




# Load runner file and create it if not there
current_run_file = ".\\current_run.json"

if os.path.exists(current_run_file) is False:
    temp_dic = {}
    temp_dic["run"] = 0
    temp_dic["errors"] = []

    with open(current_run_file, 'w') as outfile:
        json.dump(temp_dic, outfile)

with open(current_run_file, 'r') as outfile:
    data = json.load(outfile)
    current_run_index = data["run"]


# Check config file
config_file = ".\\gen-config-linear-nodes-15-80.json"

with open(config_file, 'r') as outfile:
    data = json.load(outfile)
    total_number_of_runs = len(data.keys())





# Do main loop run on the remaining number of runs to do
init_time = time.time()
error_messages = ""

for i in range(current_run_index, total_number_of_runs):
    try:
        Visum.ExecuteScriptFile("D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\auto-network-builder-advanced.py")
    except Exception as e:
        error_messages += str(e)

        with open(current_run_file, 'r') as outfile:
            temp_dic = json.load(outfile)

        with open(current_run_file, 'w') as outfile:
            temp_dic["errors"].append(str(e))
            json.dump(temp_dic, outfile)




# Teardown
del Visum

total_time = time.time() - init_time

# raise Exception("Total time needed: " + str(total_time) + " Errors: " + str(error_messages))


with open(current_run_file, 'r') as outfile:
    temp_dic = json.load(outfile)

with open(current_run_file, 'w') as outfile:
    temp_dic["total_time_needed"] = total_time
    json.dump(temp_dic, outfile)


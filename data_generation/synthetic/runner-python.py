import platform
import os
import time
import json
import subprocess
import sys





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


# Configs for scripts
script_path = [sys.executable, 
"D:\\Dropbox\\Dropbox\\Documents\\Transportation Systems Engineering\\Thesis\\repo\\4_step_model_surrogate\\data_generation\\synthetic\\auto-network-builder-advanced.py"]

# Do main loop run on the remaining number of runs to do
init_time = time.time()
error_messages = ""
current_processes = []
max_num_processes = 3   # For 10 scenarios =>  1: 77 seconds, 2: 47 seconds, 3: 44 seconds, 4: 44 seconds, 5: 44 seconds,  10: 42 seconds


for i in range(current_run_index, total_number_of_runs):
    
    # Wait until process is ready
    if len(current_processes) >= max_num_processes:
        current_processes[0].communicate()
        del current_processes[0]
    
    # Run external python script 
    try:
        p = subprocess.Popen(script_path)
        current_processes.append(p)
        time.sleep(0.2)

        print("Current: " + str(i) + " / " + str(total_number_of_runs) + "          ETA: {:.2f}".format(((time.time() - init_time)/(i - current_run_index + 0.1)) * (total_number_of_runs - i)) + " seconds")

    # Check exceptions
    except Exception as e:
        error_messages += str(e)

        with open(current_run_file, 'r') as outfile:
            temp_dic = json.load(outfile)

        with open(current_run_file, 'w') as outfile:
            temp_dic["errors"].append(str(e))
            json.dump(temp_dic, outfile)



# Wait for all processes to finish
for p in current_processes:
    p.communicate()



# Teardown
total_time = time.time() - init_time


with open(current_run_file, 'r') as outfile:
    temp_dic = json.load(outfile)

with open(current_run_file, 'w') as outfile:
    temp_dic["total_time_needed"] = total_time
    json.dump(temp_dic, outfile)







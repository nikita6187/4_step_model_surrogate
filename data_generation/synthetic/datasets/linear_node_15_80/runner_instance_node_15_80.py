import sys
import time
import datetime
import os
import subprocess
import shutil


# Manages the running of a dataset with nodes from 15-80


# Find out whether to load existing or create new
print("Continue generating existing dataset (Y) or create new one (N)?")
i1 = input('').lower()
loading = None

if i1 == "y":
    loading = True
elif i1 == "n":
    loading = False
else:
    raise Exception("Unknown input!")

if loading:
    print("Please enter relative path to folder to continue running")
    path_to_load = input('')


# create new dataset folders
def create_new_main_folder():
    new_folder_main = str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S"))
    new_folder_visum = new_folder_main + "/generated_visum/"
    new_folder_json = new_folder_main + "/generated_json/"

    os.makedirs(new_folder_visum)
    os.makedirs(new_folder_json)

    return new_folder_main


if loading:
    new_folder_main = path_to_load
else:
    new_folder_main = create_new_main_folder()


# Add more config stuff
current_run_file_path = new_folder_main + "/current_run.json"
config_path = "gen-config-linear-nodes-15-80.json"
generation_script_file_path = "../../procedural-network-generator.py"
dataset_path = new_folder_main + "/"

# Copy the config and script
shutil.copyfile(config_path, dataset_path + config_path)
shutil.copyfile(generation_script_file_path, dataset_path + "script_running.py")


# Run
script_path = [sys.executable, "../../../runner.py", current_run_file_path, config_path, generation_script_file_path,
               dataset_path]

subprocess.run(script_path)





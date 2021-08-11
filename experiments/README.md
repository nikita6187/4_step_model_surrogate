# Experiments

In this folder all experiments are done.

The experiment plan can be found in `/organisation/6. Experiment Plan.xlsx`. 

## Structure

- All data used located in `/data`
    - Note: some data too large for github, so backed up in personal Dropbox
    - `cache_manager.py` manages a dataset processing cache 
    

- Each experiment file is a standalone python script, with all data being logged into the respective `logs` folder next 
to it
    - The files are organized by task, subtask, dataset, dataset modification and then model class
    - To make logging standardized, the `experiment_logger.py` provides some helper functions
    - It also saves the model and the output




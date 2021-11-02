import bz2
import datetime
import os
import shutil
import sys
import pickle
import json
import numpy as np


class ExperimentLogger:

    def __init__(self, experiment_file_path, grid_search=False):

        # Note down paths of experiment file
        self.experiment_file_path = experiment_file_path
        self.experiment_file_folder = os.path.dirname(self.experiment_file_path)

        # Create new logs folder
        self.logs_folder = None
        if grid_search:
            input_run = input("New run (Y) or continue from existing (N)? ").lower()
            if input_run == "y":
                self._create_new_logs_folder()
            else:
                input_folder = input("Please enter name of log folder to continue running (the date+time name)")
                self.logs_folder = "logs/" + input_folder + "/"
        else:
            self._create_new_logs_folder()

        # Copy script over to the logs folder
        shutil.copyfile(self.experiment_file_path, self.logs_folder + "experiment_script.py")

        # Configure logging
        self.terminal = sys.stdout
        self.log = open(self.logs_folder + "logfile.log", "a")

        # Remember number of vis
        self.num_viz = 0

    def _create_new_logs_folder(self):
        new_folder_main = "/logs/" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + "/"
        self.logs_folder = self.experiment_file_folder + new_folder_main
        os.makedirs(self.logs_folder)

    def get_logs_folder(self):
        return self.logs_folder

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

        # seems to work
        self.log.close()
        self.log = open(self.logs_folder + "logfile.log", "a")

    def flush(self):
        # this flush method is needed for python 3 compatibility.
        # this handles the flush command by doing nothing.
        # you might want to specify some extra behavior here.
        pass

    def save_model_pickle(self, model, model_appendix=""):
        """
        Saves the model as pickle file.
        :param model: Model python object
        :param model_appendix: appendix to add to model saving
        """
        print("Logger: Compressing and saving model")
        with bz2.BZ2File(self.logs_folder + "model_" + str(model_appendix) + ".pbz2", 'wb') as handle:
            pickle.dump(model, handle)

    def load_model_pickle(self, model_appendix=""):
        """
        Saves the model as pickle file.
        :param model_appendix: appendix to add to model loading
        """
        print("Logger: loading model")
        with bz2.BZ2File(self.logs_folder + "model_" + str(model_appendix) + ".pbz2", 'rb') as handle:
            model = pickle.load(handle)
        return model

    def visualization_path(self):
        self.num_viz += 1
        return self.logs_folder + "viz_" + str(self.num_viz) + ".html"

    def save_dictionary(self, name, data):
        """
        Saves a dictionary as JSON with the provided name.
        :param name: Str name (without json appendix)
        :param data: Python dictionary.
        :return:
        """
        with open(self.logs_folder + name + '.json', 'w') as outfile:
            json.dump(data, outfile, indent=4)

    def check_dictionary_exists(self, name):
        """
        Checks if given JSON file exists in local folder
        :param name: Name without json appendix
        :return: True if exists, else false
        """
        return os.path.isfile(self.logs_folder + name + '.json')

    def load_dictionary(self, name):
        """
        Loads given dictionary from local folder.
        :param name: Name without json appendix
        :return: Python dictionary
        """
        with open(self.logs_folder + name + '.json') as f:
            data = json.load(f)
        return data

    @staticmethod
    def print_histogram(a, bins=20, width=70):

        if np.max(a) >= 1000:
            # Create manual bins for traffic count data
            bins = list(range(0, 2000, 100))
            num_bins = len(bins) - 1
        else:
            # Create automatic bins for everything else
            bins = bins
            num_bins = bins

        h, b = np.histogram(a, bins)

        for i in range(0, num_bins):
            print('{:12.2f}  | {:{width}s} {}'.format(
                b[i],
                '#' * int(width * h[i] / np.amax(h)),
                h[i],
                width=width))
        print('{:12.2f}  |'.format(b[num_bins]))



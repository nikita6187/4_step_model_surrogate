import bz2
import datetime
import os
import shutil
import sys
import pickle


class ExperimentLogger:

    def __init__(self, experiment_file_path):

        # Note down paths of experiment file
        self.experiment_file_path = experiment_file_path
        self.experiment_file_folder = os.path.dirname(self.experiment_file_path)

        # Create new logs folder
        new_folder_main = "/logs/" + str(datetime.datetime.now().strftime("%Y_%m_%d___%H_%M_%S")) + "/"
        self.logs_folder = self.experiment_file_folder + new_folder_main
        os.makedirs(self.logs_folder)

        # Copy script over to the logs folder
        shutil.copyfile(self.experiment_file_path, self.logs_folder + "experiment_script.py")

        # Configure logging
        self.terminal = sys.stdout
        self.log = open(self.logs_folder + "logfile.log", "a")

        # Rember number of vis
        self.num_viz = 0

    def get_logs_folder(self):
        return self.logs_folder

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # this flush method is needed for python 3 compatibility.
        # this handles the flush command by doing nothing.
        # you might want to specify some extra behavior here.
        pass

    def save_model_pickle(self, model):
        """
        Saves the model as pickle file.
        :param model: Model python object
        """
        print("Logger: Compressing and saving model")
        with bz2.BZ2File(self.logs_folder + "model.pbz2", 'wb') as handle:
            pickle.dump(model, handle)

    def visualization_path(self):
        self.num_viz += 1
        return self.logs_folder + "viz_" + str(self.num_viz) + ".html"


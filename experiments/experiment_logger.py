import datetime
import os
import shutil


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

    def get_logs_folder(self):
        return self.logs_folder







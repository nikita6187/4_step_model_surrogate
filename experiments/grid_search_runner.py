import numpy as np
import itertools


class GridSearchRunner:

    def __init__(self, parameter_dictionary, logger, verbose=False):
        """
        Init the grid search runner.
        :param parameter_dictionary: Dictionary of which parameters to try out. Each key should be a list of parameters
        to consider. The keys provided will also be the ones given back to be used.  Example:
        ```
        parameter_dictionary = {
            "num_layers": [2, 8, 10],
            "alpha": [0.1, 0.001],
        }

        Provides instances e.g.:
        parameters_to_use = {"num_layer": 2, "alpha": 0.1}
        ```
        :param logger: The experiment logger instance
        :param verbose: Whether to provide running information
        """
        self.parameter_dictionary = parameter_dictionary
        self.logger = logger
        self.verbose = verbose

        self.num_permutations = np.prod([len(self.parameter_dictionary[k]) for k in self.parameter_dictionary.keys()])
        self._permutation_dictionary_keys = list(self.parameter_dictionary.keys())

        temp_list = []
        for key in self._permutation_dictionary_keys:
            temp_list.append(self.parameter_dictionary[key])

        self._raw_permutations = list(itertools.product(*temp_list))

        # oading logic
        self.save_dictionary_name = "results_dic"

        if self.logger.check_dictionary_exists(self.save_dictionary_name):
            self.save_dictionary = self.logger.load_dictionary(self.save_dictionary_name)
            self.current_index = int(self.save_dictionary["running_index"]) + 1
        else:
            self.current_index = 0
            self.save_dictionary = {}

    def get_next_permutation(self):

        if self.verbose:
            print("Current iteration: " + str(self.current_index + 1) + " / " + str(self.num_permutations))

        # Create perm dictionary
        next_perm = self._raw_permutations[self.current_index]
        new_dic = {}
        for key, idx in zip(self._permutation_dictionary_keys, range(len(self._permutation_dictionary_keys))):
            new_dic[key] = next_perm[idx]

        # Add dictionary to save later
        self.save_dictionary[self.current_index] = new_dic

        self.current_index += 1
        return self.current_index - 1, new_dic

    def save_permutation_score_and_model(self, index, score_dictionary, model):
        # save model
        self.logger.save_model_pickle(model, model_appendix=str(index))

        # ave scores and perm in dictionary
        self.save_dictionary[index]["scores"] = score_dictionary
        self.save_dictionary["running_index"] = index

        # save scores locally
        self.logger.save_dictionary(name=self.save_dictionary_name, data=self.save_dictionary)


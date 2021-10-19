import inspect
import hashlib
import os
import pickle
import shutil
import bz2


class CacheManager:

    def __init__(self, dataset_name=None, dataset_cache_folder_path=None):

        if dataset_cache_folder_path is None:
            self.dataset_cache_folder_path = r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\experiments\dataset_cache\cache"
        elif dataset_cache_folder_path == "linux":
            self.dataset_cache_folder_path = r"/home/nikita/TSE/4_step_model_surrogate/experiments/dataset_cache/cache"
        else:
            self.dataset_cache_folder_path = dataset_cache_folder_path
        self.data_name = "data.pbz2"
        self.dataset_name = dataset_name

    def __call__(self, load_function, force_fresh_load=False):
        """

        :param load_function: Reference to load function. Either use 0 input params (if no dataset name provided). Or
        use one input for the data indices tuple (train_indices, valid_ind, test_ind).
        :param force_fresh_load: Force to fresh load data
        :return: Returns what the load_function normally returns.
        """

        # First do check_indices gathering
        check_indices = None
        if self.check_indices_exists():
            check_indices = self.load_check_indices()

        # Then process cache
        function_source = inspect.getsource(load_function)
        function_hash = hashlib.sha224(function_source.encode('utf-8')).hexdigest()

        # check if cache with hash already exists
        cache_exists = os.path.exists(os.path.join(self.dataset_cache_folder_path, function_hash))
        return_obj = None

        if cache_exists and force_fresh_load is False:
            # load from cache
            print("Cache Manager: loading from cache")
            #with open(os.path.join(self.dataset_cache_folder_path, function_hash, self.data_name), 'rb') as handle:

            with bz2.BZ2File(os.path.join(self.dataset_cache_folder_path, function_hash, self.data_name), 'rb') as handle:
                return_obj = pickle.load(handle)

        else:
            # else load fresh and save to cache
            print("Cache Manager: data loading fresh")

            if cache_exists:
                # Delete old cache
                shutil.rmtree(os.path.join(self.dataset_cache_folder_path, function_hash))

            if check_indices is not None:
                return_obj = load_function(check_indices)
            else:
                return_obj = load_function()

            print("Cache Manager: finished loading data, post processing cache")
            os.mkdir(os.path.join(self.dataset_cache_folder_path, function_hash))

            # with open(os.path.join(self.dataset_cache_folder_path, function_hash, self.data_name), 'wb') as handle:

            with bz2.BZ2File(os.path.join(self.dataset_cache_folder_path, function_hash, self.data_name), 'wb') as handle:
                pickle.dump(return_obj, handle)

        # Do data controls
        assert return_obj is not None, "Cache Manager: Return object is none!"

        # Return data
        return return_obj

    def save_check_indices(self, check_indices):
        """
        Saves the indices for later use if they don't exist yet.
        :param check_indices: Tuple of three lists [train_indices, valid_indices, test_indices].
        """
        if self.check_indices_exists() is False:
            with bz2.BZ2File(self.dataset_cache_folder_path + "/" + self.dataset_name + ".pbz2", 'wb') as handle:
                pickle.dump(check_indices, handle)

    def load_check_indices(self):
        """
        Loads the indices for later use.
        :return: Tuple of three lists [train_indices, valid_indices, test_indices].
        """
        with bz2.BZ2File(os.path.join(self.dataset_cache_folder_path, self.dataset_name + ".pbz2"), 'rb') as handle:
            return_obj = pickle.load(handle)

        return return_obj

    def check_indices_exists(self):
        """
        :return: Returns true if check_indices tuple exists
        """
        return os.path.isfile(os.path.join(self.dataset_cache_folder_path, self.dataset_name + ".pbz2"))

    @staticmethod
    def get_dataset_name_munich_10k_linear_15_80():
        return "munich_10k_linear_15_80"

    @staticmethod
    def get_dataset_name_combined_munich_synthetic_10k_linear_15_80():
        # Same as above so to use munich dataset validation and test indices
        return "munich_10k_linear_15_80"


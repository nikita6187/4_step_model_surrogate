import inspect
import hashlib
import os
import pickle
import shutil
import bz2


class CacheManager:

    def __init__(self, dataset_cache_folder_path=None):

        if dataset_cache_folder_path is None:
            self.dataset_cache_folder_path = r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\experiments\dataset_cache\cache"
        elif dataset_cache_folder_path == "linux":
            self.dataset_cache_folder_path = r"/media/nikita/Large/Dropbox/Dropbox/Documents/Transportation Systems Engineering/Thesis/repo/4_step_model_surrogate/experiments/dataset_cache/cache"
        else:
            self.dataset_cache_folder_path = dataset_cache_folder_path
        self.data_name = "data.pbz2"

    def __call__(self, load_function, force_fresh_load=False):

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


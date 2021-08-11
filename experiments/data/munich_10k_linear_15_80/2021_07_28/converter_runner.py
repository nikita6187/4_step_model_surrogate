from data_importer.DataConverter import DataConverter


paths_to_data = [r"/media/nikita/Large/Dropbox/Dropbox/Documents/Transportation Systems Engineering/Thesis/repo/4_step_model_surrogate/data_generation/augmented/datasets/linear_node_15_80_munich_10k/2021_07_22___10_57_07/generated_json"]
path_to_save_pickle_object = r"2021_07_28_10k_munich.pickle"
dc = DataConverter(paths_to_data, path_to_save_pickle_object)()



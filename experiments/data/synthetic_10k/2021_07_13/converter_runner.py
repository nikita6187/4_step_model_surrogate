from data_importer.DataConverter import DataConverter


paths_to_data = [r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_generation\synthetic\datasets\linear_node_15_80_10k\\2021_07_07___12_29_30\generated_json\\"]
path_to_save_pickle_object = r"2021_07_13_10k_synthetic.pickle"
dc = DataConverter(paths_to_data, path_to_save_pickle_object)()



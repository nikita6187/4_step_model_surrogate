from data_importer.DataConverter import DataConverter


paths_to_data = [r"D:\Dropbox\Dropbox\Documents\Transportation Systems Engineering\Thesis\repo\4_step_model_surrogate\data_generation\synthetic\datasets\linear_node_15_80_10k\2021_07_29___08_44_39\generated_json\\"]
path_to_save_pickle_object = r"2021_07_29_10k_synthetic.pickle"
dc = DataConverter(paths_to_data, path_to_save_pickle_object)()



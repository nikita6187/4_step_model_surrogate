import pickle

with open("model.pkl", 'rb') as handle:
    model = pickle.load(handle)


print("Here!")


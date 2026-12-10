import os

from datasets import load_dataset, load_from_disk

FILE_PATH = "./data/connections"
DATASET = "eric27n/NYT-Connections"

def load_data():
    """ Loads the dataset from FILE_PATH """
    if os.path.exists(FILE_PATH):
        return load_from_disk(FILE_PATH)

    dataset = load_dataset(DATASET)
    dataset.save_to_disk(FILE_PATH)

    return dataset
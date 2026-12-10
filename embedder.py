import os

import gensim.downloader as api
from gensim.models import KeyedVectors

from config import MODEL_NAME, MODEL_PATH

def load_model():
    if os.path.exists(MODEL_PATH):
        return KeyedVectors.load(MODEL_PATH, mmap="r")

    print("downloading model...")
    model = api.load(MODEL_NAME)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    return model

class Embedder:

    def __init__(self):
        self.model = load_model()

    def embed(self, word: str):
        # models are case sensitive and may use _ to join words
        for w in (word.lower(), word.capitalize(), word, '_'.join(word.split())):
            if w in self.model: 
                return self.model[w]

        raise KeyError(f"'{word}' not in vocabulary")

# embedding model
WORD2VEC = "word2vec-google-news-300"
GLOVE = "glove-wiki-gigaword-300"
FASTTEXT = "fasttext-wiki-news-subwords-300"

MODEL_NAME = FASTTEXT
MODEL_PATH = f"./models/{MODEL_NAME}.kv"

# solver method
SOLVE_METHOD = "optimal" # greedy | optimal
N_GAMES = 500

# misc
RESULTS_DIR = "results"
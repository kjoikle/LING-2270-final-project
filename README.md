# LING 2270 Final Project

Solves NYT Connections puzzles with pretrained word embeddings. Each board's 16 words are embedded, pairwise cosine similarities are computed, and the words are split into four groups of four by one of two solvers:

- **greedy**: repeatedly picks the most similar group of 4 from the remaining words
- **optimal**: searches every partition of the board and picks the one with the highest total similarity

Supported embeddings (via gensim): word2vec (Google News), GloVe (Wiki Gigaword), and fastText (Wiki News subwords). Data comes from the [`eric27n/NYT-Connections`](https://huggingface.co/datasets/eric27n/NYT-Connections) dataset on Hugging Face.

## Running

Note: you must use Python 3.13 to be compatible with all of the dependencies.
You can use the following commands to create a virtual environment for Python 3.13

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

Then run the following commands to install dependencies and run the program.

```bash
pip install -r requirements.txt
python main.py          # print results to the console
python main.py --save   # also write games.json + summary.json to results/<timestamp>/
```

The first run downloads the dataset to `data/` and the embedding model to `models/`, which can take a while. Later runs load them from disk.

Settings are in [config.py](config.py):

- `MODEL_NAME`: `WORD2VEC`, `GLOVE`, or `FASTTEXT`
- `SOLVE_METHOD`: `"greedy"` or `"optimal"`
- `N_GAMES`: how many games to evaluate (starting from game 1)

Games with a word missing from the model's vocabulary are skipped and counted as errors.

## Results

Saved runs for every model and solver combination (500 games each) are in [results/](results/). Each folder's `summary.json` reports category accuracy, full-solve rate, and per-level accuracy (yellow, green, blue, purple).

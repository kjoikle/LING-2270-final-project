import numpy as np

from itertools import combinations
from embedder import Embedder

def group_score(group, sim_matrix):
    """Average pairwise similarity within a group of word indices."""
    pairs = list(combinations(group, 2))
    return sum(sim_matrix[i][j] for i, j in pairs) / len(pairs)

def solve_board(board, embedder):
    """Greedy approach to solving the puzzle. Choose the most similar group of 4 at any given time and repeat. """
    embeddings = []
    for w in board:
        embed_w = embedder.embed(w)
        embeddings.append(embed_w)

    remaining = list(range(len(board)))
    groups = []

    vecs = np.array(embeddings)
    norm = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sim_matrix = norm @ norm.T

    while len(remaining) > 4:
        best = max(combinations(remaining, 4),
                   key=lambda g: group_score(g, sim_matrix))
        groups.append([board[i] for i in best])
        remaining = [i for i in remaining if i not in best]

    groups.append([board[i] for i in remaining])
    return groups
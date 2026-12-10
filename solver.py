import numpy as np

from itertools import combinations

def group_score(group, sim_matrix):
    """Average pairwise similarity within a group of word indices"""
    pairs = list(combinations(group, 2))
    return sum(sim_matrix[i][j] for i, j in pairs) / len(pairs)

def get_sim_matrix(board, embedder):
    embeddings = []
    for w in board:
        embed_w = embedder.embed(w)
        embeddings.append(embed_w)

    vecs = np.array(embeddings)
    norm = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sim_matrix = norm @ norm.T

    return sim_matrix

def solve_board_greedy(board, embedder): 
    """Greedy approach to solving the puzzle. Choose the most similar group of 4 at any given time and repeat. """
    remaining = list(range(len(board)))
    groups = []

    sim_matrix = get_sim_matrix(board, embedder)

    while len(remaining) > 4:
        best = max(combinations(remaining, 4),
                    key=lambda g: group_score(g, sim_matrix))
        groups.append([board[i] for i in best])
        remaining = [i for i in remaining if i not in best]

    groups.append([board[i] for i in remaining])
    return groups

def best_partition(remaining, group_scores):
    """Return (score, groups) for the best way to split `remaining` (sorted word
    indices) into groups of 4. Score is the sum of the group scores."""
    if len(remaining) == 4:
        group = tuple(remaining)
        return group_scores[group], [group]

    first, rest = remaining[0], remaining[1:]
    best_score, best_groups = float("-inf"), None

    for companions in combinations(rest, 3):
        group = (first,) + companions
        left = [i for i in rest if i not in companions]
        sub_score, sub_groups = best_partition(left, group_scores)
        total = group_scores[group] + sub_score
        if total > best_score:
            best_score, best_groups = total, [group] + sub_groups

    return best_score, best_groups

def solve_board_optimal(board, embedder):
    """Tests every possible configuration of groups and maximizes overall similarity"""

    sim_matrix = get_sim_matrix(board, embedder)

    group_scores = {}

    for group in combinations(range(len(board)), 4):
        group_scores[group] = group_score(group, sim_matrix)

    _, best_groups = best_partition(list(range(len(board))), group_scores)
    return [[board[i] for i in g] for g in best_groups]


def solve_board(board, embedder, method):
    """Solve the puzzle using method. If method is not one of known options, return None """
    if method == "greedy":
        return solve_board_greedy(board, embedder)
    elif method == "optimal":
        return solve_board_optimal(board, embedder)
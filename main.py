from dataclasses import dataclass
import numpy as np

import data
from embedder import Embedder
from solver import solve_board

def get_games(start, end):
    dataset = data.load_data()
    
    game_ids = range(start, end+1)
    games = {} # id -> (board, word_groups)

    for id in game_ids:
        game = dataset['train'].filter(lambda row: row['Game ID'] == id)
        word_groups = [[] for _ in range(4)]
        board = []
        for row in game:
            group = row['Group Level']
            word = row['Word']
            word_groups[group].append(word)
            board.append(word)
        games[id] = (board, word_groups)

    return games

def main():
    games = get_games(1,500)

    total_categories_correct = 0
    total_games = 0
    games_with_error = 0

    embedder = Embedder()

    for id, game in games.items():
        board, groups = game

        if not board: continue

        try:
            guess = solve_board(board, embedder)
        except Exception as e:
            games_with_error += 1
            print(f"Skipping game {id}: {type(e).__name__}: {e}\n")
            continue

        result = get_result(guess, groups)

        total_games += 1
        total_categories_correct += result.num_correct

        print("Game ID: ", id)
        print("Num Correct: ", result.num_correct)
        print("Per Category:  ", result.per_category)
        print("GUESS: ", guess)
        print("ACTUAL: ", groups)

        print("\n")

    print("Average categories correct: ", total_categories_correct / (total_games * 4))
    print("Games with error: ", games_with_error, " out of ", games_with_error + total_games)

@dataclass
class GameResult:
    num_correct: int
    per_category: list[bool]    

def get_result(guess, actual):
    guess_sets = [set(group) for group in guess]
    actual_sets = [set(group) for group in actual]
    num_correct = sum(1 for g in guess_sets if g in actual_sets)
    per_category = per_category = [g in actual_sets for g in guess_sets]

    return GameResult(num_correct, per_category)
    
if __name__ == "__main__":
    main()
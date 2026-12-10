import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
import numpy as np

import data
from embedder import Embedder
from solver import solve_board

from config import SOLVE_METHOD, N_GAMES, RESULTS_DIR

LEVEL_NAMES = ["yellow", "green", "blue", "purple"]

def get_games(start, end):
    """ Returns {game_id: (board, groups)} with groups indexed by difficulty level """
    train = data.load_data()['train']

    games = {} # id -> (board, word_groups)

    for id, group, word in zip(train['Game ID'], train['Group Level'], train['Word']):
        if not start <= id <= end:
            continue
        board, word_groups = games.setdefault(id, ([], [[] for _ in range(4)]))
        word_groups[group].append(word)
        board.append(word)

    return dict(sorted(games.items()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="save results to the results/ folder")
    args = parser.parse_args()

    # fetch games
    games = get_games(1,N_GAMES)

    total_categories_correct = 0
    total_games = 0
    games_with_error = 0
    full_solves = 0
    level_correct = [0] * 4
    game_records = []

    embedder = Embedder()

    start_time = time.perf_counter()

    # attempt each game
    for id, game in games.items():
        board, groups = game

        if not board: continue

        try:
            guess = solve_board(board, embedder, SOLVE_METHOD)
        except Exception as e:
            games_with_error += 1
            print(f"Skipping game {id}: {type(e).__name__}: {e}\n")
            game_records.append({"game_id": id, "error": f"{type(e).__name__}: {e}"})
            continue

        # parse guess to get metrics
        result = get_result(guess, groups)

        total_games += 1
        total_categories_correct += result.num_correct
        full_solves += result.num_correct == 4
        for level, correct in enumerate(result.per_level):
            level_correct[level] += correct

        # record attempt
        game_records.append({
            "game_id": id,
            "num_correct": result.num_correct,
            "per_level": dict(zip(LEVEL_NAMES, result.per_level)),
            "per_guess": result.per_guess,
            "guess": guess,
            "actual": groups,
        })

        print("Game ID: ", id)
        print("Num Correct: ", result.num_correct)
        print("Per Guess:  ", result.per_guess)
        print("Per Level:  ", result.per_level)
        print("GUESS: ", guess)
        print("ACTUAL: ", groups)

        print("\n")

    total_time = time.perf_counter() - start_time

    summary = {
        "solve_method": SOLVE_METHOD,
        "total_time_sec": total_time,
        "time_per_game_sec": total_time / total_games,
        "games_scored": total_games,
        "games_with_error": games_with_error,
        "category_accuracy": total_categories_correct / (total_games * 4),
        "average_categories_per_game": total_categories_correct / total_games,
        "full_solves": full_solves,
        "full_solve_rate": full_solves / total_games,
        "per_level_accuracy": {
            name: level_correct[i] / total_games for i, name in enumerate(LEVEL_NAMES)
        },
    }

    print("Category accuracy: ", summary["category_accuracy"])
    print("Average categories correct per game: ", summary["average_categories_per_game"])
    print("Full solves: ", full_solves, " out of ", total_games)
    print("Per level accuracy: ", summary["per_level_accuracy"])
    print("Games with error: ", games_with_error, " out of ", games_with_error + total_games)
    print(f"Total time: {total_time:.2f}s ({summary['time_per_game_sec']:.2f}s per game)")

    if args.save:
        save_results(game_records, summary)

def save_results(game_records, summary):
    run_dir = os.path.join(RESULTS_DIR, datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(run_dir)

    with open(os.path.join(run_dir, "games.json"), "w") as f:
        json.dump(game_records, f, indent=2)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved results to {run_dir}/")

@dataclass
class GameResult:
    num_correct: int
    per_guess: list[bool]  # was each guessed group correct, in the order the solver picked them
    per_level: list[bool]  # was each actual group found, in difficulty order (yellow, green, blue, purple)

def get_result(guess, actual):
    guess_sets = [set(group) for group in guess]
    actual_sets = [set(group) for group in actual]
    num_correct = sum(1 for g in guess_sets if g in actual_sets)
    per_guess = [g in actual_sets for g in guess_sets]
    per_level = [a in guess_sets for a in actual_sets]

    return GameResult(num_correct, per_guess, per_level)

if __name__ == "__main__":
    main()

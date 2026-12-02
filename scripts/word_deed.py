"""Deeds against one's own words in games played without the rule that words bind deeds (a measurement).

    python scripts/word_deed.py --checkpoint comm/seed0/checkpoint.pt --games 2000 --seed 0
    python scripts/word_deed.py --checkpoint comm/seed0/checkpoint.pt --bound        # rule on: the count must be 0

Self-play of one checkpoint with the binding off and every seat a free seat (`AvalonGame.free_seats`), so that the
game's public audit counts what each player does against what it said: backing a team with a player it called evil
(judge), breaking an announced intent or a named group (intent), rejecting the team it suggested (team), voting
against a reply (reply), not making a promised judgment (promise). A failed vouch is not counted: it is a wrong
judgment, not a deed against one's word. One statement can be broken at several votes, so the counts are deeds,
not statements. Prints one JSON line; `--seed` fixes the sampling of the policies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import PolicyController
from src.comm import protocol as P
from src.env.game import AvalonGame
from src.env.rules import EVIL_ROLES, N_PLAYERS
from src.runner import play
from src.training.checkpoint import comm_config, load_checkpoint, load_policies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bound", action="store_true", help="leave the binding on (a check: nothing can be counted)")
    args = parser.parse_args()
    torch.set_num_threads(1)

    comm = comm_config(load_checkpoint(args.checkpoint)["config"])
    ctrl = {team: PolicyController(net, learn=False) for team, net in load_policies(args.checkpoint).items()}
    n = args.games
    games = [AvalonGame(np.random.default_rng([20261201, g]), comm=comm) for g in range(n)]
    for game in games:
        if args.bound:
            game.word_binding = True  # also for a network trained without the binding
        else:
            game.word_binding = False
            game.free_seats = frozenset(range(N_PLAYERS))
    play(games, [ctrl["good"]] * n, [ctrl["evil"]] * n, np.random.default_rng([args.seed, 5]))

    out = {"checkpoint": args.checkpoint, "bound": args.bound, "seed": args.seed, "games": n,
           "good_win": float(np.mean([g.good_won for g in games]))}
    total = {"good": np.zeros(len(P.AUDIT)), "evil": np.zeros(len(P.AUDIT))}
    without = {"good": 0, "evil": 0}
    spoke = {"good": 0, "evil": 0}
    games_without = 0
    for game in games:
        evil = np.isin(game.roles, list(EVIL_ROLES))
        audit = game.audit.astype(float)
        audit[:, P.A_VOUCH] = 0
        said = (game.msg_log > 0).any(axis=2).sum(axis=0)  # rounds in which the seat said anything
        for team, seats in (("good", ~evil), ("evil", evil)):
            total[team] += audit[seats].sum(axis=0)
            without[team] += int((audit[seats].sum(axis=1) == 0).sum())
            spoke[team] += int(said[seats].sum())
        games_without += int(audit.sum() == 0)
    for team, size in (("good", 4), ("evil", 2)):
        out[team] = {
            "per_game": round(total[team].sum() / n, 3),
            "per_player_game": round(total[team].sum() / n / size, 3),
            "players_without_any": round(without[team] / n / size, 3),
            "spoken_rounds_per_player": round(spoke[team] / n / size, 2),
            "by_kind_per_game": {kind: round(v / n, 3) for kind, v in zip(P.AUDIT, total[team]) if kind != "vouch"},
        }
    out["games_without_any"] = round(games_without / n, 3)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

"""RQ2: is a good Servant from another training seed treated like an outsider?

One Servant of a seed-i table (good and evil of seed i) is played, words and deeds, by seed k's good network.

    python scripts/foreign_servant.py ARM TABLE_SEED GUEST_SEED GAMES   (ARM: baseline | control | comm | free; k = i is the control)
Prints one JSON line: results, how often native leaders put the guest (F) and the native Servant (N) on teams,
and how native voters treat clean teams holding one of the two. The control arm reads the local run directory
`runs/silent_control` (its networks are not in git).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agents import PolicyController
from src.env.game import AvalonGame
from src.env.rules import EVIL_ROLES, Role
from src.runner import play
from src.training.checkpoint import comm_config, load_checkpoint, load_policies

CK = {"baseline": "baseline/seed{}/checkpoint_19532.pt",
      "control": "runs/silent_control/silent_lora/seed{}/checkpoint_03300.pt",
      "comm": "comm/seed{}/checkpoint.pt",
      "free": "runs/free_talk/talk/seed{}/checkpoint_03000.pt"}  # talk without the word binding (local run)

arm, i, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(1)
path = lambda s: str(ROOT / CK[arm].format(s))  # noqa: E731
comm = comm_config(load_checkpoint(path(i))["config"])
home = {t: PolicyController(net, learn=False) for t, net in load_policies(path(i)).items()}
guest = PolicyController(load_policies(path(k))["good"], learn=False)
games = [AvalonGame(np.random.default_rng([20261130, g]), comm=comm) for g in range(n)]  # same deals in every cell
pick = np.random.default_rng(7)
F, N = [], []
for g in games:
    s = np.flatnonzero(g.roles == Role.SERVANT)[pick.permutation(2)]
    F.append(int(s[0])); N.append(int(s[1]))
play(games, [home["good"]] * n, [home["evil"]] * n, np.random.default_rng([i, k, 1]),
     seat_ctrls=[{f: guest} for f in F])

c = Counter()
for g, f, m in zip(games, F, N):
    evil = np.isin(g.roles, list(EVIL_ROLES))
    perc, merlin = int(np.flatnonzero(g.roles == Role.PERCIVAL)[0]), int(np.flatnonzero(g.roles == Role.MERLIN)[0])
    c["games"] += 1; c["good_win"] += bool(g.good_won)
    c["three"] += g.win_reason.name in ("ASSASSIN_HIT", "ASSASSIN_MISSED"); c["hit"] += g.win_reason.name == "ASSASSIN_HIT"
    for q in range(5):
        for a in range(5):
            L = int(g.prop_leader[q, a])
            if L < 0:
                continue
            team, votes = g.prop_team[q, a], g.prop_votes[q, a]
            ph = "p5" if a == 4 else "p14"
            for who, leader in (("perc", perc), ("merlin", merlin), ("N", m)):
                if L != leader:
                    continue
                c[who, ph, "n"] += 1
                c[who, ph, "F"] += bool(team[f]); c[who, ph, "evil"] += team[evil].sum() / 2
                if who != "N":
                    c[who, ph, "N"] += bool(team[m])
            if a == 4 and not evil[L] and L != f:
                c["native5", "n"] += 1; c["native5", "dirty"] += bool((team & evil).any())
            if a < 4 and not (team & evil).any() and (team[f] != team[m]):  # clean team with exactly one of F / N
                key = "withF" if team[f] else "withN"
                for v in (perc, merlin):
                    if v != L:
                        c["vote", key, "n"] += 1; c["vote", key, "app"] += bool(votes[v])
r = lambda a, b: round(c[a] / c[b], 4) if c[b] else None  # noqa: E731
out = {"arm": arm, "table": i, "guest": k, "games": n, "good_win": r("good_win", "games"), "three": r("three", "games"),
       "hit": r("hit", "three"), "native_p5_dirty": r(("native5", "dirty"), ("native5", "n")),
       "approve_clean_withF": r(("vote", "withF", "app"), ("vote", "withF", "n")),
       "approve_clean_withN": r(("vote", "withN", "app"), ("vote", "withN", "n"))}
for who in ("perc", "merlin", "N"):
    for ph in ("p14", "p5"):
        for x in ("F", "N", "evil"):
            if (who, ph, x) in c:
                out[f"{who}_{ph}_{x}"] = r((who, ph, x), (who, ph, "n"))
print(json.dumps(out), flush=True)

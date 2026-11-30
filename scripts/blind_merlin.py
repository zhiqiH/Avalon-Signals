"""RQ2: does Merlin pass what he knows to his team through public actions? A test by blinding him.

A blinded player proposes and votes from a Servant's observation of its own seat: the role field says Servant, the
private knowledge is gone and the deduction fields and the vote guard use only what a Servant knows. Everything
else (the other seats, the deals, the networks) stays as it is.

    python scripts/blind_merlin.py ARM SEED CONDITION GAMES      (ARM: baseline | control)

Conditions:
    none          nobody blinded (the reference)
    merlin_p14    Merlin blinded in the proposals and votes of proposals 1-4 of every mission
    merlin_p5     Merlin blinded only on the fifth proposal of a mission
    merlin_all    Merlin blinded in every proposal and vote
    percival_p14  Percival blinded in proposals 1-4 (placebo: same edit, a role whose knowledge is not this channel)

If Merlin's knowledge reaches his team through his early proposals and votes, blinding him there should make the
fifth-proposal teams of the other good leaders hold evil more often and lower the good win rate, while blinding
Percival there should not. Prints one JSON line. The control arm reads the local run directory
`runs/silent_control` (its networks are not in git). Only silent networks: in Comm, Merlin's knowledge also
reaches his speech, which this test does not blind.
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
from src.agents.base import ActResult, Request
from src.env.game import AvalonGame
from src.env.rules import EVIL_ROLES, MAX_PROPOSALS, Phase, Role
from src.runner import play
from src.training.checkpoint import comm_config, load_checkpoint, load_policies

CK = {"baseline": "baseline/seed{}/checkpoint_19532.pt",
      "control": "runs/silent_control/silent_lora/seed{}/checkpoint_03300.pt"}
CONDITIONS = {"none": (None, None), "merlin_p14": (Role.MERLIN, "p14"), "merlin_p5": (Role.MERLIN, "p5"),
              "merlin_all": (Role.MERLIN, "all"), "percival_p14": (Role.PERCIVAL, "p14")}


class _AsServant:
    """Within the block, `game` shows `seat` as a Servant to every reader of roles and private knowledge."""

    _CACHES = ("_knowledge_roles", "_knowledge", "_deduction_cache")

    def __init__(self, game: AvalonGame, seat: int):
        self.game, self.seat = game, seat

    def __enter__(self):
        g = self.game
        self.saved = (g.roles, {k: g.__dict__[k] for k in self._CACHES if k in g.__dict__})
        roles = g.roles.copy()
        roles[self.seat] = Role.SERVANT
        g.roles = roles  # a new array: the knowledge cache is keyed on its identity
        g._deduction_cache = None
        return g

    def __exit__(self, *exc):
        g = self.game
        g.roles = self.saved[0]
        for k in self._CACHES:
            g.__dict__.pop(k, None)
        g.__dict__.update(self.saved[1])


class Blind:
    """Plays one seat with `inner`, from a Servant's view in the decisions `window` selects."""

    learn = False

    def __init__(self, inner: PolicyController, window: str | None):
        self.inner, self.window = inner, window

    def _blind(self, game: AvalonGame) -> bool:
        if self.window is None or game.phase not in (Phase.PROPOSE, Phase.VOTE):
            return False
        last = game.attempt == MAX_PROPOSALS - 1
        return {"p14": not last, "p5": last, "all": True}[self.window]

    def act(self, requests: list[Request], rng: np.random.Generator) -> ActResult:
        out = np.zeros(len(requests), dtype=np.int64)
        blind = [i for i, r in enumerate(requests) if self._blind(r.game)]
        sighted = [i for i in range(len(requests)) if i not in set(blind)]
        if sighted:
            out[sighted] = self.inner.act([requests[i] for i in sighted], rng).actions
        if blind:
            proxies = [_AsServant(requests[i].game, requests[i].player) for i in blind]
            for p in proxies:
                p.__enter__()
            try:
                reqs = [Request(requests[i].game_idx, requests[i].game, requests[i].player,
                                requests[i].game.legal_mask(requests[i].player)) for i in blind]
                out[blind] = self.inner.act(reqs, rng).actions
            finally:
                for p in proxies:
                    p.__exit__()
        return ActResult(out)


def main() -> None:
    arm, seed, cond, n = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    role, window = CONDITIONS[cond]
    torch.set_num_threads(1)
    path = str(ROOT / CK[arm].format(seed))
    comm = comm_config(load_checkpoint(path)["config"])
    nets = load_policies(path)
    home = {t: PolicyController(net, learn=False) for t, net in nets.items()}
    seat_player = Blind(PolicyController(nets["good"], learn=False), window)  # also in "none", so every cell is played alike
    games = [AvalonGame(np.random.default_rng([20261201, g]), comm=comm) for g in range(n)]  # same deals in every cell
    seats = [int(np.flatnonzero(g.roles == (role or Role.MERLIN))[0]) for g in games]
    play(games, [home["good"]] * n, [home["evil"]] * n, np.random.default_rng([seed, 2]),
         seat_ctrls=[{s: seat_player} for s in seats])

    c = Counter()
    for g in games:
        evil = np.isin(g.roles, list(EVIL_ROLES))
        merlin = int(np.flatnonzero(g.roles == Role.MERLIN)[0])
        c["games"] += 1
        c["good_win"] += bool(g.good_won)
        c["three"] += g.win_reason.name in ("ASSASSIN_HIT", "ASSASSIN_MISSED")
        c["hit"] += g.win_reason.name == "ASSASSIN_HIT"
        for q in range(5):
            for a in range(5):
                leader = int(g.prop_leader[q, a])
                if leader < 0:
                    continue
                team, votes = g.prop_team[q, a].astype(bool), g.prop_votes[q, a]
                dirty = bool((team & evil).any())
                if a == MAX_PROPOSALS - 1 and not evil[leader] and leader != merlin:
                    c["p5", "n"] += 1
                    c["p5", "dirty"] += dirty
                    if q == 0:
                        c["p5q1", "n"] += 1
                        c["p5q1", "dirty"] += dirty
                if a < MAX_PROPOSALS - 1:
                    if leader == merlin:
                        c["merlin_prop", "n"] += 1
                        c["merlin_prop", "dirty"] += dirty
                    else:  # every player votes on every proposal; True = approve
                        key = "dirty" if dirty else "clean"
                        c["merlin_vote", key, "n"] += 1
                        c["merlin_vote", key, "app"] += bool(votes[merlin])
            c["missions"] += g.prop_leader[q, 0] >= 0
            c["reached_p5"] += g.prop_leader[q, MAX_PROPOSALS - 1] >= 0

    def r(a, b):
        return round(c[a] / c[b], 4) if c[b] else None

    print(json.dumps({
        "arm": arm, "seed": seed, "condition": cond, "games": n, "checkpoint": CK[arm].format(seed),
        "good_win": r("good_win", "games"), "three": r("three", "games"), "hit": r("hit", "three"),
        "missions_reaching_p5": r("reached_p5", "missions"),
        "p5_dirty_other_good_leaders": r(("p5", "dirty"), ("p5", "n")), "p5_n": c["p5", "n"],
        "p5_dirty_other_good_leaders_q1": r(("p5q1", "dirty"), ("p5q1", "n")), "p5_q1_n": c["p5q1", "n"],
        "merlin_p14_proposals_dirty": r(("merlin_prop", "dirty"), ("merlin_prop", "n")),
        "merlin_p14_approves_clean": r(("merlin_vote", "clean", "app"), ("merlin_vote", "clean", "n")),
        "merlin_p14_approves_dirty": r(("merlin_vote", "dirty", "app"), ("merlin_vote", "dirty", "n")),
    }), flush=True)


if __name__ == "__main__":
    main()

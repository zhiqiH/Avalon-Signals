"""scripts/evaluate.py with the word binding lifted for one team or for everybody (a measurement, never used in
training).

    python scripts/evaluate_unbound.py all  --checkpoint comm/seed0/checkpoint.pt --games 2000 --out all_free.json
    python scripts/evaluate_unbound.py good --checkpoint comm/seed0/checkpoint.pt --games 2000 --out good_free.json
    python scripts/evaluate_unbound.py evil --checkpoint comm/seed0/checkpoint.pt --games 2000 --out evil_free.json

`all` switches the rule off (`AvalonGame.word_binding = False`). `good` / `evil` make that team's seats free seats
(`AvalonGame.free_seats`, the switch of a human's seat): its players speak as before and their deeds are no longer
bound by their words, while the other team's still are. In both cases a deed against one's own words is counted in
the public audit instead, which a network that reads messages sees. Every other argument is evaluate.py's.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.game import AvalonGame
from src.env.rules import EVIL_ROLES


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("all", "good", "evil"):
        sys.exit(__doc__)
    who = sys.argv[1]
    if who == "all":
        AvalonGame.word_binding = False
    else:
        def seats(game) -> frozenset:
            evil = np.isin(game.roles, [int(r) for r in EVIL_ROLES])
            return frozenset(int(s) for s in np.flatnonzero(evil if who == "evil" else ~evil))
        AvalonGame.free_seats = property(seats, lambda game, value: None)
    script = str(Path(__file__).with_name("evaluate.py"))
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

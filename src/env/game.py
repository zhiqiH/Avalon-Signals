"""Six-player Avalon state machine.

The game stores public history in absolute seats; `observation.encode` rotates it into each
player's relative frame. Hidden roles live in `roles` and must only be read by the referee,
by `private_knowledge`, and by offline analysis -- never by agents directly.

With an enabled `CommConfig`, every quest opens with a DISCUSS phase before its first proposal (one
message per player, starting left of the leader, the leader last); proposals after a rejection follow
without discussion. Three successes lead to EVIL_DISCUSS (Morgana, then the Assassin) before the
assassination; see `comm.protocol`. In those phases `step` takes messages instead of actions.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from ..comm import protocol as P  # module import: comm.protocol itself imports from this package
from . import actions as A
from .rules import (
    APPROVALS_NEEDED,
    DISCUSSION_PHASES,
    EVIL_ROLES,
    MAX_PROPOSALS,
    N_PLAYERS,
    N_QUESTS,
    QUEST_SIZES,
    ROLE_DECK,
    WINS_NEEDED,
    Phase,
    Role,
    WinReason,
)


class AvalonGame:
    # Good players cannot make two votes that can only lose: they approve the forced fifth proposal (a fifth
    # rejection ends the game), and with two quests failed they reject a team that holds an evil player in every
    # evil pair their own knowledge still allows. Set to False only to measure play without the guard.
    good_guard = True
    # In a communication game a player's words bind its own actions (comm.protocol, "words bind deeds"), and a
    # leader approves its own proposal. Set to False only to measure play without the binding; a configuration
    # with `comm.word_binding: false` sets it to False on each of its games.
    word_binding = True
    # Seats the word rules do not bind (a human at the table; set on the instance): their messages need not follow
    # the message rules and their words do not limit their actions. What they do against their words is counted
    # in the public audit like anyone's would be without the binding. The vote guard still holds for them,
    # unless they are also listed in `unguarded_seats` (a human may make a losing vote).
    free_seats: frozenset = frozenset()
    unguarded_seats: frozenset = frozenset()

    def __init__(self, rng: np.random.Generator | None = None, comm: P.CommConfig | None = None):
        self.comm = comm if comm is not None else P.CommConfig()
        if not self.comm.word_binding:
            self.word_binding = False
        self.reset(rng if rng is not None else np.random.default_rng())

    def reset(self, rng: np.random.Generator) -> "AvalonGame":
        self.roles = np.array(rng.permutation(np.array(ROLE_DECK)), dtype=np.int8)
        self.leader = int(rng.integers(N_PLAYERS))
        self.quest = 0
        self.attempt = 0
        self.phase = Phase.DISCUSS if self.comm.enabled else Phase.PROPOSE
        self.team = np.zeros(N_PLAYERS, dtype=bool)  # team under vote or on the current quest
        self.successes = 0
        self.fails = 0
        self.good_won: bool | None = None
        self.win_reason: WinReason | None = None
        self.assassin_target = -1

        # Public history, indexed [quest, attempt] and absolute seats.
        self.prop_leader = np.full((N_QUESTS, MAX_PROPOSALS), -1, dtype=np.int8)
        self.prop_team = np.zeros((N_QUESTS, MAX_PROPOSALS, N_PLAYERS), dtype=bool)
        self.prop_voted = np.zeros((N_QUESTS, MAX_PROPOSALS), dtype=bool)
        self.prop_votes = np.zeros((N_QUESTS, MAX_PROPOSALS, N_PLAYERS), dtype=bool)  # True = approve
        self.prop_approved = np.zeros((N_QUESTS, MAX_PROPOSALS), dtype=bool)
        self.quest_result = np.full(N_QUESTS, -1, dtype=np.int8)  # -1 not played, 0 success, 1 fail
        self.quest_fails = np.zeros(N_QUESTS, dtype=np.int8)
        self.quest_team = np.zeros((N_QUESTS, N_PLAYERS), dtype=bool)

        # Private memory: each player's own quest cards, -1 none, 0 success, 1 fail.
        self.quest_cards = np.full((N_PLAYERS, N_QUESTS), -1, dtype=np.int8)

        # Discussion: how many have spoken in the current discussion, and the public message log
        # (one discussion per quest, indexed [quest, speaker]; the evil talk by speaker).
        self.speak_idx = 0
        if self.comm.enabled:
            self.msg_log = np.full((N_QUESTS, N_PLAYERS, P.N_MSG_HEADS), -1, dtype=np.int8)
            self.msg_feat = np.zeros((N_QUESTS, N_PLAYERS, P.MSG_FEAT_DIM), dtype=np.int8)
            self.evil_log = np.full((N_PLAYERS, P.N_MSG_HEADS), -1, dtype=np.int8)
            self.evil_feat = np.zeros((N_PLAYERS, P.MSG_FEAT_DIM), dtype=np.int8)
        # Public count per player of deeds against its own words (comm.protocol.AUDIT); stays zero in the silent game.
        self.audit = np.zeros((N_PLAYERS, len(P.AUDIT)), dtype=np.int8)
        return self

    # ------------------------------------------------------------------ queries
    @property
    def done(self) -> bool:
        return self.phase == Phase.DONE

    @property
    def team_size(self) -> int:
        return QUEST_SIZES[self.quest]

    @property
    def in_discussion(self) -> bool:
        return self.phase in DISCUSSION_PHASES

    @property
    def speakers(self) -> list[int]:
        """Speaking order of the current discussion: left of the leader round to the leader; Morgana, Assassin."""
        if self.phase == Phase.DISCUSS:
            return [(self.leader + k) % N_PLAYERS for k in range(1, N_PLAYERS)] + [self.leader]
        if self.phase == Phase.EVIL_DISCUSS:
            return [self.seat_of(Role.MORGANA), self.seat_of(Role.ASSASSIN)]
        return []

    def is_evil_seat(self, seat: int) -> bool:
        return int(self.roles[seat]) in EVIL_ROLES

    def seat_of(self, role: Role) -> int:
        return int(np.flatnonzero(self.roles == role)[0])

    def acting_players(self) -> list[int]:
        if self.phase == Phase.PROPOSE:
            return [self.leader]
        if self.phase == Phase.VOTE:
            return list(range(N_PLAYERS))
        if self.phase == Phase.QUEST:
            return [int(s) for s in np.flatnonzero(self.team)]
        if self.phase == Phase.ASSASSINATE:
            return [self.seat_of(Role.ASSASSIN)]
        if self.in_discussion:
            return [self.speakers[self.speak_idx]]
        return []

    def legal_mask(self, player: int) -> np.ndarray:
        """Legal game actions (none during discussions, where players send messages instead)."""
        mask = np.zeros(A.N_ACTIONS, dtype=bool)
        bound = self.word_binding and self.comm.enabled and player not in self.free_seats
        if self.phase == Phase.PROPOSE and player == self.leader:
            teams = slice(A.TEAM_OFFSET, A.TEAM_OFFSET + len(A.TEAMS_BY_SIZE[self.team_size]))
            mask[teams] = True
            if bound:
                # Its words leave at least one team (the message masks see to that). Where teams are talked about,
                # it proposes one of the cleanest of those by the record (the rule on suggestions: with itself,
                # unless the configuration lets a team leave the speaker out);
                # in any case not one the vote guard would make it reject, if it has a choice.
                words = P.word_teams(self, player)
                clean = P.clean_teams(self, player) if self.comm.is_open("team") else words
                for ok in (clean, words & ~self.guarded_teams(player), words):
                    if ok.any():
                        mask[teams] = ok
                        break
        elif self.phase == Phase.VOTE:
            word = P.word_vote(self, player) if bound else None
            mask[A.REJECT] = word is not True
            mask[A.APPROVE] = word is not False
            if self.good_guard and not self.is_evil_seat(player) and player not in self.unguarded_seats:
                if self.attempt == MAX_PROPOSALS - 1:
                    mask[A.APPROVE], mask[A.REJECT] = True, False
                elif self.fails == WINS_NEEDED - 1 and self.certainly_dirty(player):
                    mask[A.APPROVE], mask[A.REJECT] = False, True
        elif self.phase == Phase.QUEST and self.team[player]:
            mask[A.SUCCESS] = True
            mask[A.FAIL] = self.is_evil_seat(player)  # good players can only succeed
        elif self.phase == Phase.ASSASSINATE and self.roles[player] == Role.ASSASSIN:
            named = P.named_merlin(self, player) if bound else None  # it strikes the player it named as Merlin
            for seat in range(N_PLAYERS):
                if not self.is_evil_seat(seat) and named in (None, seat):
                    mask[A.assassin_action(player, seat)] = True
        return mask

    def guarded_teams(self, player: int) -> np.ndarray:
        """(teams of the current size,) bool, in `player`'s relative frame: the teams the vote guard makes it reject
        (two quests failed, and the team holds an evil player in every evil pair it still thinks possible)."""
        from .observation import _PAIR_MEMBERS, possible_evil_pairs  # observation imports this module

        n = len(A.TEAMS_BY_SIZE[self.team_size])
        if (not self.good_guard or self.is_evil_seat(player) or player in self.unguarded_seats
                or self.fails != WINS_NEEDED - 1):
            return np.zeros(n, dtype=bool)
        teams = np.zeros((n, N_PLAYERS), dtype=bool)
        teams[:, (player + np.arange(N_PLAYERS)) % N_PLAYERS] = P.TEAM_MEMBERS[self.team_size][1:1 + n]
        pairs = _PAIR_MEMBERS[possible_evil_pairs(self, player)]
        return (pairs[:, None, :] & teams[None, :, :]).any(axis=2).all(axis=0)

    def certainly_dirty(self, player: int) -> bool:
        """Whether the team under vote holds an evil player in every evil pair `player` still thinks possible."""
        from .observation import _PAIR_MEMBERS, possible_evil_pairs  # observation imports this module

        return bool((_PAIR_MEMBERS[possible_evil_pairs(self, player)] & self.team).any(axis=1).all())

    def private_knowledge(self, player: int) -> tuple[np.ndarray, np.ndarray]:
        """(known_evil, merlin_candidates) in absolute seats, as allowed by the player's role.

        Cached per player for the current `roles` array (callers must not modify the returned arrays).
        """
        if getattr(self, "_knowledge_roles", None) is not self.roles:
            self._knowledge_roles, self._knowledge = self.roles, {}
        if player not in self._knowledge:
            self._knowledge[player] = self._private_knowledge(player)
        return self._knowledge[player]

    def _private_knowledge(self, player: int) -> tuple[np.ndarray, np.ndarray]:
        known_evil = np.zeros(N_PLAYERS, dtype=bool)
        candidates = np.zeros(N_PLAYERS, dtype=bool)
        role = int(self.roles[player])
        evil = np.isin(self.roles, list(EVIL_ROLES))
        if role == Role.MERLIN or role in EVIL_ROLES:
            known_evil = evil
        elif role == Role.PERCIVAL:
            # An unordered pair: the encoding never reveals which candidate is Merlin.
            candidates = (self.roles == Role.MERLIN) | (self.roles == Role.MORGANA)
        return known_evil, candidates

    # ------------------------------------------------------------------ transitions
    def step(self, actions: Mapping[int, int | np.ndarray], message_checked: bool = False) -> None:
        """Apply the simultaneous actions of all `acting_players()` (in a discussion: the speaker's message).

        `message_checked` skips the legality check of a message the caller already validated
        (`comm.protocol.check_messages`, as the runner does for whole batches).
        """
        acting = self.acting_players()
        if sorted(actions) != acting:
            raise ValueError(f"expected actions for {acting}, got {sorted(actions)}")
        if self.in_discussion:
            speaker, msg = next(iter(actions.items()))
            if not message_checked:
                P.check_message(self, speaker, msg, free=speaker in self.free_seats)
            self._speak(speaker, np.asarray(msg, dtype=np.int8))
            return
        for p, a in actions.items():
            if not self.legal_mask(p)[a]:
                raise ValueError(f"illegal action {a} for player {p} in phase {self.phase.name}")

        if self.phase == Phase.PROPOSE:
            self._propose(actions[self.leader])
        elif self.phase == Phase.VOTE:
            self._vote(actions)
        elif self.phase == Phase.QUEST:
            self._run_quest(actions)
        elif self.phase == Phase.ASSASSINATE:
            self._assassinate(next(iter(actions.items())))

    def _propose(self, action: int) -> None:
        q, a = self.quest, self.attempt
        self.team[:] = False
        self.team[list(A.decode_team(self.leader, action, self.team_size))] = True
        self.prop_leader[q, a] = self.leader
        self.prop_team[q, a] = self.team
        if self.comm.enabled:
            self._audit_backing(self.leader)
            self.audit[self.leader, P.A_REPLY] += P.against_reply(self, self.leader, backs=True)
        self.phase = Phase.VOTE

    def _audit_backing(self, player: int) -> None:
        """Count it against `player` if the team it now backs goes against its own message of this round."""
        judged_evil, broken_intent = P.backs_against_word(self, player)
        self.audit[player, P.A_JUDGE] += judged_evil
        self.audit[player, P.A_INTENT] += broken_intent

    def _speak(self, speaker: int, msg: np.ndarray) -> None:
        if self.phase == Phase.DISCUSS and speaker in self.free_seats and self.comm.can_speak("alignment"):
            promised = P.promised_judgments(self, speaker)  # everybody else is held to its promises by the masks
            judged = msg[P.H_JUDGE:P.H_JUDGE + P.N_OTHERS]
            self.audit[speaker, P.A_PROMISE] += int(((promised > P.J_NONE) & (judged != promised)).sum())
        if self.phase == Phase.DISCUSS:
            self.msg_log[self.quest, speaker] = msg
            self.msg_feat[self.quest, speaker] = P.message_features(speaker, msg, self.team_size)
        else:
            self.evil_log[speaker] = msg
            self.evil_feat[speaker] = P.message_features(speaker, msg, QUEST_SIZES[0])  # no team in the evil talk
        self.speak_idx += 1
        if self.speak_idx == len(self.speakers):
            self.phase = Phase.PROPOSE if self.phase == Phase.DISCUSS else Phase.ASSASSINATE
            self.speak_idx = 0

    def _vote(self, actions: Mapping[int, int]) -> None:
        q, a = self.quest, self.attempt
        approve = np.array([actions[p] == A.APPROVE for p in range(N_PLAYERS)])
        self.prop_voted[q, a] = True
        self.prop_votes[q, a] = approve
        approved = int(approve.sum()) >= APPROVALS_NEEDED
        self.prop_approved[q, a] = approved
        if self.comm.enabled and a < MAX_PROPOSALS - 1:  # the forced fifth proposal tests nobody's word
            for p in range(N_PLAYERS):
                if p == self.leader:  # counted when it proposed
                    continue
                if approve[p]:
                    self._audit_backing(p)
                elif P.is_own_suggestion(self, p):
                    self.audit[p, P.A_TEAM] += 1
                self.audit[p, P.A_REPLY] += P.against_reply(self, p, backs=bool(approve[p]))
        self.leader = (self.leader + 1) % N_PLAYERS  # leadership passes after every vote
        if approved:
            self.quest_team[q] = self.team
            self.phase = Phase.QUEST
        else:
            self.attempt += 1
            self.team[:] = False
            if self.attempt == MAX_PROPOSALS:
                self._finish(good_won=False, reason=WinReason.FIVE_REJECTIONS)
            else:
                self.phase = Phase.PROPOSE

    def _run_quest(self, actions: Mapping[int, int]) -> None:
        q = self.quest
        n_fail = 0
        for p, act in actions.items():
            failed = act == A.FAIL
            self.quest_cards[p, q] = int(failed)
            n_fail += failed
        self.quest_fails[q] = n_fail
        self.quest_result[q] = int(n_fail > 0)
        if n_fail > 0:
            self.fails += 1
            if self.comm.enabled:  # whoever vouched for a member of the failed team
                for p in range(N_PLAYERS):
                    self.audit[p, P.A_VOUCH] += int((P.vouched_for(self, p) & self.team).sum())
        else:
            self.successes += 1
        self.quest += 1
        self.attempt = 0
        self.team[:] = False
        if self.fails == WINS_NEEDED:
            self._finish(good_won=False, reason=WinReason.THREE_FAILS)
        elif self.successes == WINS_NEEDED:
            self.phase = Phase.EVIL_DISCUSS if self.comm.is_open("alignment") else Phase.ASSASSINATE
        else:
            self.phase = Phase.DISCUSS if self.comm.enabled else Phase.PROPOSE

    def _assassinate(self, player_action: tuple[int, int]) -> None:
        player, act = player_action
        target = A.to_absolute(player, act - A.ASSASSIN_OFFSET)
        self.assassin_target = target
        if self.roles[target] == Role.MERLIN:
            self._finish(good_won=False, reason=WinReason.ASSASSIN_HIT)
        else:
            self._finish(good_won=True, reason=WinReason.ASSASSIN_MISSED)

    def _finish(self, good_won: bool, reason: WinReason) -> None:
        self.good_won = good_won
        self.win_reason = reason
        self.phase = Phase.DONE

    # ------------------------------------------------------------------ logging
    def to_record(self) -> dict:
        """Full game record for offline analysis (includes hidden roles)."""
        n_quests_played = int((self.quest_result >= 0).sum())
        proposals = []
        for q in range(N_QUESTS):
            for a in range(MAX_PROPOSALS):
                if self.prop_leader[q, a] < 0:
                    continue
                proposals.append({
                    "quest": q,
                    "attempt": a,
                    "leader": int(self.prop_leader[q, a]),
                    "team": [int(s) for s in np.flatnonzero(self.prop_team[q, a])],
                    "approvals": [int(s) for s in np.flatnonzero(self.prop_votes[q, a])],
                    "approved": bool(self.prop_approved[q, a]),
                })
        record = {
            "roles": [Role(int(r)).name for r in self.roles],
            "good_won": self.good_won,
            "win_reason": self.win_reason.name if self.win_reason is not None else None,
            "quest_results": [int(r) for r in self.quest_result[:n_quests_played]],
            "quest_fails": [int(f) for f in self.quest_fails[:n_quests_played]],
            "quest_cards": self.quest_cards.tolist(),
            "proposals": proposals,
            "assassin_target": self.assassin_target,
        }
        if self.comm.enabled:
            record["comm"] = {s: self.comm.is_open(s) for s in P.SLOTS}
            record["discussions"] = []
            for q in range(N_QUESTS):
                if not (self.msg_log[q, :, 0] >= 0).any():
                    continue
                leader = int(self.prop_leader[q, 0]) if self.prop_leader[q, 0] >= 0 else self.leader  # still talking
                order = [(leader + k) % N_PLAYERS for k in range(1, N_PLAYERS)] + [leader]
                record["discussions"].append({"quest": q, "leader": leader, "messages": [
                    P.decode_message(self.msg_log[q, s], s, QUEST_SIZES[q]) for s in order if self.msg_log[q, s, 0] >= 0
                ]})
            order = [self.seat_of(Role.MORGANA), self.seat_of(Role.ASSASSIN)]
            record["evil_talk"] = [P.decode_message(self.evil_log[s], s, QUEST_SIZES[0])
                                   for s in order if self.evil_log[s, 0] >= 0]
        return record

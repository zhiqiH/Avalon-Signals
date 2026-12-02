# Structured Communication in Six-Player Avalon

Graduate term project for **CS 7329 Reinforcement Learning** at Southern Methodist University (Fall 2026).

What do agents gain from talking in a hidden-role game? This project trains multi-agent reinforcement learning agents to play six-player *The Resistance: Avalon*. They first play **in silence**, using only public actions such as team proposals, votes and mission results. Then they play with a **structured message channel** in which a statement needs a basis on the public record and binds what its speaker may do next. The talk is built so that a person at the table can read it and hold the speaker to it. The project measures what such talk changes: who wins, and what it gives away.

This README is the design of the project and the results of its final version, trained on 2026-11-27 and 28, next to two arms trained from the same start for comparison: one without a message channel, and one with the channel but without the rule that words bind deeds (Section 8).

## 1 Research Questions

| | Question | Main evidence |
|---|---|---|
| **RQ1** Game balance | Relative to the silent baseline, which team gains when the players can talk? | Good win rate within and across training seeds; probability of three successful missions; assassination accuracy given three successes |
| **RQ2** Implicit signaling | In silent play, do public actions carry hidden information that other players use? | Cross-seed play and a partner who votes and proposes "with a foreign accent"; the question is whether such a channel exists, not how to decode it |
| **RQ3** Concealment | What does talk give away about Merlin, and how do the agents learn to hide it? | Assassination accuracy by who speaks for each seat; which kinds of statement let an observer pick Merlin; how often Merlin says what he knows to be false |

An earlier plan asked which message slot accounts for the effect of communication, with one training configuration per slot. It was dropped: the slots do not work apart from each other once words bind deeds, and the project's aim moved from splitting "communication" into parts to getting one talking agent whose speech makes sense at a table.

**Why reinforcement learning.** Each player sees only part of the state and must infer identities from the game history while making sequential decisions. Reward arrives only at the end of a game, and good ways to propose, vote and speak are not known in advance. Self-play policy gradient methods can learn such policies, and silent and talking play can then be compared under controlled conditions.

**Why silence is the baseline.** Silent play has fewer decisions and no cheap-talk problem of messages being ignored, so it trains into a stable baseline that the talking agents start from. The question is therefore what communication *adds*, without assuming a direction. Talk may help good players coordinate, but it may also help evil players deceive or find Merlin.

**Readable talk is a requirement of the design, not a research question.** That statements rest on the public record and that speakers act on them is enforced by the protocol and checked before any result is read (Section 7, acceptance checks); so is play next to partners with plain human logic. Win rate is an observation, not the goal: a higher win rate reached through talk that only an agent's own training partners understand would count against it.

## 2 Related Work

| Work | Approach | Relation to this project |
|---|---|---|
| DeepRole [1] | Five-player Avalon; CFR with deductive reasoning and a value network; no language | Precedent for strong silent play, which supports silence as the baseline |
| Is it Percival time yet? [2] | Descriptive statistics of 61 human games | Source of metrics: Percival claims, the first failed mission, evil coordination failures; not causal |
| Strategist [3] | LLM with tree search | Its appendix has six-player human games with and without discussion, but without Percival and Morgana and without controlled training |
| Lan et al. [4] | LLM agents in six-player Avalon with Percival and Morgana | Behavior categories (camouflage, sharing, persuasion) for RQ3 |
| RLupus [5] | Werewolf; PPO-trained discrete signals for villagers | Closest precedent: villager win rate rose from 0.044 without communication to at most 0.45, and more bandwidth did not always help |
| RIAL [6], Cao et al. [7] | Messages trained as RL actions; self-interested agents struggle to use cheap talk | How messages are trained, and the main risk |
| Lowe et al. [8] | Measuring emergent communication | Separating "a message carries information" from "a listener uses it" |
| Kottur et al. [13], Lewis et al. [14] | Languages that agents invent solve their task without being interpretable [13]. In negotiation dialogue, reinforcement learning with both agents updating diverged from human language, so the partner was a fixed supervised model [14] | The problem the training recipe is for. The listening stage likewise holds one side fixed (the speaker) |
| Language drift: Lee et al. [15], Lu et al. [16], Lazaridou et al. [17] | A pretrained language drifts once agents are tuned for task reward. Countered by auxiliary constraints (language-model likelihood, visual grounding) [15], by repeated imitation of a teacher copied from the student (seeded iterated learning) [16], or by reranking the samples of a language model; [17] also gives a taxonomy of drift | Names what the two anchors are against (semantic drift). Those works hold on to human language data; here there is none, and meaning is held by protocol rules and a rule teacher |
| Lowe et al., S2P [18] | Supervised learning on human data followed by self-play beats the reverse order; schedules that combine the two | Closest precedent for "distill first, then reinforce". Here the supervision comes from a hand-written rule teacher, and listeners include opponents |
| piKL [19], RL-DiL-piKL [20], Cicero [21] | A KL penalty towards an imitation-learned human policy keeps search and self-play human-like in chess, Go and no-press Diplomacy [19, 20]. Cicero's dialogue model is conditioned on intents, a set of planned actions [21] | Precedent for the KL anchor (there on game actions, here on messages) and for tying talk to planned deeds (there by conditioning a language model, here by rules that bind proposals and votes) |
| PPO [9], MAPPO [10] | Clipped policy gradient; practical multi-agent PPO | Training algorithm and starting hyperparameters |
| Hidden-role games [11], PSRO [12] | Equilibrium concepts for hidden-role games; best responses as a measure of distance from equilibrium | Why this project measures a learning system instead of targeting an equilibrium |

**Intended contributions.**
- A message protocol for a hidden-role game in which meaning is fixed by rules instead of being learned: a judgment needs a record that points its way, its justification is derived, and what a player says limits how it may propose and vote.
- A training recipe that keeps learned talk readable: a hand-written rule teacher is distilled into the speaker, listeners learn before speakers do, and two anchors hold the meaning of talk in place while reinforcement learning chooses what to say. Each ingredient has precedents [14–20]. What is specific here is the combination and the setting: listeners include opponents, the anchor is a rule teacher instead of human language data, and protocol rules bind words to deeds. The stages have not been compared one against another; the evidence is that learning from a blank speaker failed (Section 6) and that the trained talk passes the checks of Section 8.
- Measurements of what such talk does: win rates decomposed into the mission path and the assassination path, what statements expose about Merlin, and play with logic partners and humans.

## 3 Game Setup

**Roles.** Two Loyal Servants, Merlin, Percival, Morgana and the Assassin. Good is Merlin, Percival and the two Servants; evil is Morgana and the Assassin. The rules follow the game description in the Strategist appendix [3].

| Item | Rule |
|---|---|
| Missions and votes | Mission sizes 2-3-4-3-4. A team needs at least four approvals; a tie rejects. Five rejected proposals in one mission give the win to evil. |
| Vote guard for good players | Two votes that can only lose are not legal for a good player. On the fifth proposal of a mission it must approve. With two missions failed it must reject a team that, by its own knowledge, certainly holds an evil player. Evil players vote freely. |
| Missions | Good players must play Success; evil players choose Success or Fail. One Fail fails the mission; only the number of Fail cards is revealed. |
| End of game | Three failed missions: evil wins. Three successful missions: the Assassin names one player, and evil wins if that player is Merlin. |
| Private knowledge | Merlin sees both evil players. Percival sees Merlin and Morgana as two candidates without knowing which is which. The evil players know each other. Servants know nothing extra. |
| Randomization | Roles and the first leader are random in every game; no Lady of the Lake or other add-ons. |

Players see only the public history and the private knowledge their role allows. True roles are used only by the referee and for offline analysis.

## 4 Communication Design

The talking agents are called **Comm**, the silent ones **Silent**. Comm's protocol is set in `configs/comm.yaml`; the full rules are in `src/comm/protocol.py`.

**Timing** follows common tabletop play.
- Every mission opens with one round of public discussion before its first proposal. Players speak once each in seat order, starting left of the leader, and the leader speaks last. Then the leader proposes and everyone votes.
- After a rejected proposal, leadership passes on and the next leader proposes at once, without discussion.
- After the third successful mission, Morgana and then the Assassin each speak once to agree on who Merlin is, before the assassination.
- There is no free dialogue, but a speaker can answer the players who spoke before it in the same round (slot ⑥).

**Eight slots.** Every slot can say nothing. Masks enforce the rules below.

| Slot | Content | Values | Rules |
|---|---|---|---|
| ① Role claim | Who I claim to be | none, Servant, Percival, Merlin | Nobody claims an evil role; claims may be false. A claim stands for the rest of the game, except that a player may later claim Merlin in its place (the "jump"). Who claims Merlin may judge by the claimed sight: such a judgment needs no record, and in the message of the jump earlier judgments may be turned |
| ② Judgment | What I think each other player is | per player: none, good, evil | **A judgment needs a basis:** a player can be judged good (or evil) only if some record points that way. Before the first mission is finished nothing is on record, so nobody can judge anybody. At most two players judged evil and four judged good |
| ③ Rationale | Why I judge so | per judged player: a mission, vote or proposal record with its mission number, or the claimed role's sight | Derived, not chosen: the sight of a claimed Merlin, else the strongest record that points the judgment's way |
| ④ Team suggestion | Who should go on the mission | none, or a team of the current size | Optional. The team need not hold the speaker. It holds nobody the speaker accuses, and it must be among the cleanest teams by the public record that are open to the speaker: its total suspicion may exceed the lowest by at most 1.5, which leaves room to take up what others said. The leader makes no suggestion: its proposal follows |
| ⑤ Action intent | How I will vote this round | per player: none; **veto** (I reject any team with them); **require** (I reject any team without them) | No veto on a player judged good, no require with an accused player; some team must satisfy all conditions |
| ⑥ Reply | What I say to an earlier speaker of this round | per earlier speaker: none; **endorse** (I agree, and I approve the team you suggested); **dispute** (I disagree) | Endorsing needs a suggested team and no conflict with one's own judgments. A dispute needs a basis, which is derived: the other player accused me, we judged somebody in opposite ways, or their team holds a player I accuse |
| ⑦ Conditional promise | What I will say after this round's mission | per player: none; **fail-evil** (if they go and the mission fails, I will call them evil); **success-good** (if they go and it succeeds, I will call them good) | Closed where no discussion can follow the outcome; at most two fail-evil and three success-good promises per message |
| ⑧ Group | Which players cannot all go together | none, or the team of a failed mission without the speaker (two or more players) | The public record said aloud: at least one of them is evil. Not a group whose members the speaker calls good in the same message, and some team must stay open to the speaker |

How a record points:
- **mission record:** the player was on mission *q*, which failed (evil) or succeeded (good);
- **vote record:** the player approved mission *q*'s team that then failed, or rejected one that then succeeded (evil); the reverse points to good. A forced fifth proposal leaves no vote record;
- **proposal record:** the player led mission *q*'s team, which failed (evil) or succeeded (good).

In the evil talk before the assassination the two evil players judge good players as Servant, Merlin or Percival; the Assassin names exactly one player as Merlin and then has to strike that player.

**Words bind deeds.** What a player says limits what it may do, for both teams, through the action masks:

| Said | Bound deed |
|---|---|
| Accused a player | Does not propose them, and rejects any team that holds them, until it calls them good or names a new list of suspects |
| Announced an intent | Proposes and approves only teams that meet it in this round |
| Suggested a team | Approves exactly that team |
| Endorsed a speaker | Approves that speaker's team; a leader who endorses proposes it |
| Disputed a speaker | Rejects that speaker's team and does not propose it |
| Judged all other members of a team good | Approves that team |
| Made a promise | Makes that judgment in the next round if the condition holds |
| Named a group | Neither proposes nor approves a team that holds all of them |
| Named Merlin (Assassin) | Strikes that player |

Voters are free on the forced fifth proposal of a mission, and the good players' vote guard (Section 3) comes first. A leader approves its own proposal and proposes one of the cleanest teams that its words leave it; the team need not hold the leader, and a leader who endorsed a speaker's team proposes that team.

**No unfounded change of mind.** If a player's most recent earlier judgment of someone pointed the other way, a judgment in the new direction needs a record from a mission finished since then.

**Design principles.**
- **Meaning is set by rules, choice is left to learning.** A sentence means what it obliges its speaker to do, and a judgment can only be made where the record supports it, with the justification derived by a fixed rule. So a statement cannot be turned into a private code. What reinforcement learning decides is what a human player decides: whether to speak, about whom, which team to back, and how much to hide.
- **Lies are allowed, contradictions are not.** The referee never checks truth. Evil players accuse good ones and vouch for each other, and Merlin may accuse a player he knows to be good to cover himself; how much he does so is learned. One message cannot contradict itself, and deeds cannot contradict words.
- **Nobody has to speak.** Every slot may stay empty, team suggestions included. A team that says less also gives less away.
- **Human seats are free.** A human at the table is bound by none of this: no rule limits what the human says or does. Deeds against one's own words are counted in public for such a seat (a mark every player sees) instead of being prevented. A human may name any two or more players as a group.
- **Scope.** A message decides *what* is said. It covers the main content of about two minutes of table talk, but not wording, tone or long arguments.

**How the protocol got here.** It was reached in steps: slots whose words bound nothing; words that bind deeds; replies and conditional promises, with the team suggestion made optional and without a rule that forbade Merlin to accuse a player he knew to be good (with promises, that rule let the evil team rule out as Merlin whoever promised to accuse a good player); and last the claim to be Merlin, the group, and teams that need not hold the speaker. The last step followed human test games: a leader could not take up a team it was not on, and "at least one of these players is evil" could not be said. Only the final version is kept in this tree; the earlier steps are in the git history.

## 5 Experimental Design

**Configurations.**

| Config | Slots | Words and deeds | Purpose |
|---|---|---|---|
| Silent (`configs/baseline_silent.yaml`) | none | | Silent baseline: self-play PPO, frozen at 10 million games per seed |
| Comm (`configs/comm.yaml`) | ①–⑧, every slot optional | bound | The talking agents, trained from the frozen baseline |
| Silent control (`configs/baseline_silent.yaml`, stage `silent_lora` of the pipeline) | none | | The control of RQ1: the same start, adaptation, opponents and number of games as Comm, without a message channel |
| Free talk (`configs/comm.yaml` with `comm.word_binding: false`; `WORD_BINDING=false` in the pipeline) | ①–⑧, every slot optional | not bound; a deed against one's own words is counted in public | The second control of RQ1: Comm's training with the channel and without the rule that words bind deeds |

**Evaluations of a trained talking agent** (frozen policies, no learning, 3 seeds).

| Evaluation | What is played | Question |
|---|---|---|
| Same-seed self-play | Good and evil of one seed | Balance inside one training population (RQ1) |
| Cross-seed play | Good of one seed against evil of another | Balance without conventions shared by training partners (RQ1) |
| Silence at test time | The same policies with every slot forced to say nothing | How much the trained policy depends on the channel |
| Lifting the binding | The same policies with the rule that words bind deeds lifted for good, for evil or for everybody (`scripts/evaluate_unbound.py`) | Where the shift in balance comes from (RQ1) |
| Word and deed check | Whole games, every statement compared with the deeds that follow | Acceptance check: talk is consistent with action |
| Word against deed without the binding (`scripts/word_deed.py`) | Self-play with the rule off and every seat free, so that the public audit counts each deed against the player's own words | Whether acting on one's words is learned or only enforced |
| Private-code checks | Whether the form of a message tells the speaker's team; distance from the rule teacher | Acceptance check: talk stays readable |
| Leak probes | Which statements let an observer pick Merlin; assassination accuracy by who speaks for each seat | What talk exposes (RQ3) |
| Claims and following | Who claims which role; whether a speaker's suggestion is proposed and approved, by what the speaker claimed to be | Whether a claim carries weight with the other players |
| Logic partners | One to three good seats played by a deduction player with the rule teacher's speech | Acceptance check: play next to a partner with plain human logic |
| Human test | One human and five agents in the browser, the human unbound | Acceptance check: play with people |
| Play with a foreign partner (`scripts/foreign_servant.py`) | One Servant of a table is played by the good network of another seed, in the frozen baseline, the silent control, free talk and Comm; the same seat played by the table's own seed is the reference | Whether public actions carry a private signal (RQ2), and whether talk replaces it |

- **Controls:** Silent and Comm share the game rules, network size, algorithm and hyperparameters. The training seed is the unit of replication, with 3 seeds. Each seed's Comm network starts from the same seed's Silent network, with the new parts at zero weight: it does not read messages at first, so at the start talk changes play only through the rule that words bind deeds.
- **The comparison of RQ1** has three arms with a common start, paired by seed. From each seed's frozen baseline one arm is trained with communication (Comm), one without a message channel (the silent control), and one with the channel but without the rule that words bind deeds (free talk), with the same low-rank adaptation, the same opponents (a quarter of the games with logic partners), the same hyperparameters and the same 1,689,600 games. The baseline's evaluation is the measurement before, the arms' evaluations the measurement after. The silent control against Comm gives the effect of the communication training as a whole (the channel, the distillation, the teacher's seats, the anchors, and the rule that words bind deeds). Free talk splits that in two: it differs from the silent control by the channel and the way talk is taught, and from Comm by the rule alone.
- **What free talk shares with Comm, and what the switch takes with it.** Free talk starts from Comm's own distilled networks (the same files) and runs the listening and anchored-talk stages with one setting changed. The message rules stay: a judgment needs a basis, a message cannot contradict itself, and a promise still fixes the next round's judgment, which is a rule about words. With the rule off nobody at the table is bound, the seats the teacher speaks for and the logic partners included; a leader may reject its own proposal; a suggested team may be one the vote guard would make its speaker reject; and a deed against one's own words is counted in the public audit, which every network reads. Comm was trained in one pass. The free-talk run was stopped and resumed once early in the listening stage and once after 512,000 games of anchored talk, from its latest checkpoint each time.
- **No test-time opening of the channel:** a silent policy has never seen messages, so letting it talk at test time is meaningless.
- **No slot ablations:** see Section 1.

## 6 Training

**Environment.**
- A custom six-player state machine (six players and structured talk both need custom rules). Phase order: roles → discussion (Comm only) → proposal → vote → mission or next leader → three successes or three failures → evil talk (Comm only) → assassination → result.
- One flat 30-way action space for all phases, in seat-relative coordinates (0 is the acting player), so one network serves every seat:
  - 20 proposal actions, enumerating every legal team of the current size (C(6,2) = 15, C(6,3) = 20, C(6,4) = 15);
  - then approve/reject, Success/Fail (only evil players may play Fail), and the assassination target (the four players other than the two evil ones).
- Votes and mission cards are collected first and revealed together, so execution order leaks nothing.
- Each player's observation holds only the public history, its own role and its role's private knowledge. Percival's two candidates are an unordered set. Seats, roles and the first leader are random. The full state is kept apart from policy inputs and used only by the referee and for analysis.

**Observation.** The silent observation is a 669-dimensional information-state vector:
- the player's role and private knowledge;
- the phase, mission, attempt, leader and current team;
- the complete proposal and vote history (votes as +1 approve, −1 reject, 0 not cast; at most 5 missions × 5 proposals);
- mission results and the player's own mission cards;
- deduction fields (54): which of the 15 possible evil pairs are still consistent with the mission results (a mission with *f* Fail cards had at least *f* evil members), first from public information and then also from the player's private knowledge, plus the seats that are therefore certainly evil or certainly good in each view.

Every seat-indexed field is rotated into the acting player's frame, and a named index (`LAYOUT`) locates each field. Because the history is bounded, this vector is a complete information state, so plain MLPs suffice: no recurrence, no BPTT, and RQ2 interventions can edit the vector directly (the deduction fields must then be recomputed from the edited mission history).

**Why the deduction fields.** They add no information; they do the logical bookkeeping that DeepRole [1] does explicitly. Without them PPO does not learn this bookkeeping: states with a logically certain evil player are rare (about 5% of good votes) and a single vote decides the outcome in only about 16% of them, so the terminal reward gives little signal for them. Since Comm starts from Silent, a baseline without this bookkeeping would let communication look useful merely for passing on deductions.

Comm adds a message block (6,137 dimensions): 125 global features (17 for the state of the discussion and 108 for the public counts of deeds against words, three thresholds per count and player) plus 36 fixed message slots of 167 features each (one per mission and speaker, and one per speaker of the evil talk), rotated into the observer's frame.

**Network.**
- Independent PPO with one actor–critic per team, shared by all seats of that team; the role is an input. The actor and the critic are separate MLPs (two layers of 256 units).
- One 30-way action head with legal-action masking: illegal logits are set to a large negative value, and entropy is computed over legal actions only.
- Comm adds message heads in the speaker's frame (42 heads, 190 logits):
  - claim (4 values);
  - a judgment per other player (8 values);
  - a rationale type (5 values) and a mission number (5 values) per other player;
  - a team (up to 21 values, shared with the proposal encoding);
  - an intent per other player (3 values);
  - a reply (3 values) and its basis (4 values) per other player;
  - a promise per other player (3 values);
  - a group mark per other player (2 values).
- Sampling runs in two stages. The claim and judgments come first. Rationales, team and intents follow, with their logits conditioned on the first stage through a zero-initialized linear map, and consistency masks applied throughout. A rationale head has exactly one legal value (the derived one), so it adds nothing to the log-probability.
- The log-probability of a message is the sum over the heads used, and it enters the same PPO ratio as game actions. Derived heads (rationale, reply basis) have exactly one legal value and carry no choice.
- Messages are trained RIAL-style [6] with the game reward. DIAL is not used, because listeners include opponents. The critic sees only the player's own information.

**Reward and update.**
- Win +1, loss −1, no intermediate reward; γ = 1 with GAE (λ = 0.95) [9]. There is no reward shaping for honesty, signaling or concealment.
- The two teams' losses are summed separately, so the 4-vs-2 team sizes never weight each other.
- Switched-off slots, forced silence and other forced actions do not enter the actor loss.
- Hyperparameters are shared by Silent and Comm and were set from the PPO and MAPPO defaults [9, 10]: learning rate 3e-4, 4 epochs, minibatch 2,048, clip 0.2, value coefficient 0.5, entropy coefficient 0.01, gradient norm 0.5, normalized advantages, 512 games per iteration.

**Opponents.** In each training game, both teams use the current policies (50%), or one team is replaced by a past snapshot (25%) or by the rule-based player (25%). A snapshot is added every 10 iterations, and the pool keeps 20 per team. Only current policies learn. Rule players say nothing and ignore messages, so they are a fixed reference.

**Training pipeline.**
1. **Silent baseline.** Train Silent until its win rates against rule players are stable (gate 1: the mean over the last ~100k games differs from the previous ~100k by less than 0.02). Comm is not trained until Silent passes.
2. **Frozen baseline.** Silent is frozen at 10,000,384 games (19,532 iterations) per seed: `baseline/seed{0,1,2}/checkpoint_19532.pt`, tracked in git with the run's configuration, metrics and run info. Its win rates against rule players are flat over the last several million games, and its evaluation is in `results/tables/baseline_silent_final.json`. Remaining weaknesses were measured by replacing one behavior at test time:
   - masking the good players' residual deduction errors moves the good win rate by less than 1 point;
   - the learned Assassin hits Merlin 0.32 of the time in same-seed games, against 0.36 for a vote-reading heuristic, so the heuristic would cost good about 3 points. Across seeds the heuristic falls to 0.18, below chance, because Merlin learned decoy votes against vote readers;
   - an evil team that never approves a clean team at good's match point would cost good 2–4 points.
3. **Branching.** Comm adds its message inputs and heads to each seed's frozen Silent network. New inputs and heads start at zero weight, so the branched network plays exactly like the baseline at first. The actor changes only through low-rank updates (LoRA, rank 8); the new message parts and the critic train fully.
4. **Staged communication training** (`scripts/run_comm_pipeline.sh`), three stages:
   1. **Distillation** (4,000 games per seed, minutes). A hand-written rule teacher (`src/agents/teacher.py`) speaks; its messages are fitted into the message heads by supervised learning. The network now talks like the teacher, plays as before and does not listen yet. Reinforcement learning from a blank speaker ended in talk that only training partners understood; supervision before self-play is also the order that works with human language data [18].
   2. **Listening** (153,600 games). The speaker is frozen and only listening and acting are trained. With fixed talk of known meaning, listeners have a stable target. If both sides changed from the start, listeners would first learn to ignore talk and speakers would then have no reason to mean anything.
   3. **Anchored talk** (1,536,000 games). Speakers learn too, without an entropy bonus on messages. Two anchors hold the meaning of talk in place: a KL penalty towards the distilled speaker (as piKL does for game actions towards a human policy [19, 20]), whose weight falls from 0.1 to 0.03 and stays there, and the rule teacher itself speaking for 40% of the seats, so that listeners keep hearing talk with the teacher's meaning and no code can rely on who is speaking.
   In stages 2 and 3 a quarter of the games put a logic partner (`src/agents/logic_agent.py`), a player that deduces from the record as a person would, in one or two good seats.
5. **What the rule teacher is.** It gives every speaker "a good player's view" of the table (public suspicion plus what the mission results make certain) and speaks from it: accuse on about two records against a player, vouch on two records for, suggest the cleanest team, endorse a team close to one's own best, promise what one would then say anyway. Evil players speak from the same view except about their teammate, so the teacher favors neither team. After a failed mission every speaker names that mission's team as a group. The teacher speaks for Merlin and Percival as for a Servant, by the public record alone, except where a player has claimed its special role, so that such a claim says something. Percival claims Percival in half of the games and then leans towards his two candidates; Morgana makes the same claim equally often and leans towards her teammate and one good player. Once two missions have failed, Merlin, Percival and Morgana each claim Merlin in half of the games and accuse two players by sight: Merlin the two evil players, the others the two most suspect players they can name. What the teacher shows of a role the learned Assassin can read (Section 8).
6. **How the networks of Section 8 were trained.** In one pass of the pipeline from the frozen baseline with `configs/comm.yaml`, on 2026-11-27 and 28: 4,000 games of distillation, 153,600 of listening and 1,536,000 of anchored talk (3,000 iterations) per seed, without a restart and with the code unchanged from start to end. The result is in `comm/seed{0,1,2}/checkpoint.pt`.
7. **The silent control of Section 8.** Stage `silent_lora` of the same pipeline (`CONTROL=1`), on 2026-11-28 with the same code: from each seed's frozen baseline, 3,300 iterations (1,689,600 games, as many as listening and anchored talk together) with `configs/baseline_silent.yaml`, the LoRA rank and the opponent mix of stages 2 and 3, in one pass. Its networks are not kept in git; its evaluations are in `results/tables/silent_control/`.
8. **The free-talk arm of Section 8.** Stages 2 and 3 with `comm.word_binding: false`, from 2026-11-30 to 12-02: from the distilled networks of the Comm run of item 6, 153,600 games of listening and 1,536,000 of anchored talk per seed, with the same teacher share, anchors, adaptation and opponents. The code is that of the Comm run plus the switch. The run issued the two training commands of the pipeline with that one setting added; `WORD_BINDING=false` now does the same from the pipeline script. It was resumed twice (Section 5). Its networks are not kept in git; its evaluations are in `results/tables/free_talk/`.

**Communication diagnostics** (`scripts/comm_diagnostics.py`, `scripts/dialect_probe.py`, `scripts/trace_game.py`).
- **Talk, babble, silence:** the same frozen policies with learned talk, with random legal messages, and with every slot silenced.
- **Private code:** how well a probe tells the speaker's team from the form of its messages alone.
- **Transcripts:** whole games with roles, statements and their basis, proposals, votes, and every deed checked against the speaker's words.

## 7 Evaluation and Metrics

**Frozen evaluation.**
- Each seed plays 2,000 games per condition (1,000 per pair in cross-seed play).
- Conditions per seed: Silent (the frozen baseline and the silent control); Comm and free talk with talk, with every slot silenced, and with one to three logic partners.
- All conditions share the role assignments and first leaders, and policy sampling uses a separate stream fixed by the evaluation seed, so results are exactly reproducible. There are no training updates and no memory across games.

**RQ1 Game balance.**
- **Primary metric:** ΔGood = P(good wins | Comm) − P(good wins | Silent). Positive means communication favors good in this setting. 50% is only a symmetry reference, not a target for an asymmetric game. Silent is the silent control, which has seen as many games after the baseline as Comm (Section 5); the frozen baseline itself is given beside it. Free talk is reported next to both: it differs from the silent control by the channel and from Comm by the rule that words bind deeds.
- **Cross-seed evaluation.** Self-play learns conventions that only work inside one training population. In Silent, good wins 0.50 against its own seed's evil but 0.67 against other seeds' evil (0.46 and 0.65 without the vote guard, which Silent was trained without; `results/tables/baseline_silent_guard.json`). Every arm therefore reports a 3 × 3 matrix of good *i* against evil *j* (1,000 paired games per cell), and ΔGood is given on same-seed games (the diagonal) and cross-seed games (off the diagonal). Seeds are crossed only in evaluation, never in training.
- **Decomposition:** P(good wins) = P(three successes) × [1 − P(Assassin hits Merlin | three successes)]. Evil wins by three failures and by five rejections are reported separately. Assassination accuracy is computed only over games that reach the assassination; a random guess among the four good players hits 25%. Mission success is reported by mission number, and missions that never happen are not counted as failures.

**RQ2 Implicit signaling.** Silent is the object: without an explicit channel, public actions are the only way to pass information. The evidence is the difference between same-seed and cross-seed play (good wins 0.50 against its own seed's evil and 0.67 against another seed's), and a test in which one good Servant comes from another seed: if its teammates treat a good player who votes and proposes "with a foreign accent" like an evil one, their reading of public actions is a convention of the training population. The same test is run on the silent control, and on free talk and Comm, where the guest also speaks with its own network, to see whether an explicit channel replaces the convention. The question is whether such a channel exists; decoding it is out of scope.

**RQ3 Concealment.**

| Analysis | Measure | Caveat |
|---|---|---|
| Assassination | Accuracy given three successes, with talk and with silence | Games that reach the assassination are a selected sample |
| Which statements expose Merlin | A probe that picks Merlin among the four good players from counts of each kind of statement, with groups of statements left out | The Assassin also sees deeds, so a probe on statements is not the Assassin's view |
| Who speaks | Assassination accuracy when the rule teacher speaks for some seats (Merlin, Percival, Servants) instead of the learned speaker | Shows which habits of plain speech give Merlin away |
| Bluffing | How often Merlin accuses a player he knows to be good, or promises to | Learned, not prescribed |
| Claims | Who claims Merlin, how often a claimant's accusations are right, and the Assassin's accuracy by who claimed | Every role is free to claim |

**Acceptance checks.** These are requirements a talking agent has to meet before its results are read, not research questions.

| Check | Measure | Caveat |
|---|---|---|
| Word and deed | Per game and role: deeds against one's own words (none are possible for bound seats; this checks the implementation and counts what free seats do) | Consistency is necessary for sense, not sufficient |
| Whether talk is right | Share of accused players who are evil and of vouched players who are good, by role | Good players are allowed to be wrong, and Merlin to lie |
| Distance from the teacher | KL divergence of the learned speaker from the distilled one over training; use of each slot by team | Moving away is expected where the agents learn to hide; the question is what changes |
| Private code | Information about the speaker's team in the form of a message; cross-seed against same-seed win rates | A probe failing does not prove there is no code |
| Transcripts | Whole games read by a person | Small sample |

**Play with people** (acceptance check). Win rates and transcripts with one to three logic partners in good seats, and the human test: one human and five agents, the human's seat free (Section 4), games recorded only with consent. A language model translates between sentences and messages in both directions (Section 9).

**Statistics.** Per-seed metrics come first. Paired differences, effect sizes and 95% intervals then come from a stratified bootstrap over training seeds, with events grouped by game. Wilson intervals for a single model's win rate are given as well, but they do not replace between-seed uncertainty. The good win rate is the pre-specified primary metric. Identity probes split train and test sets by whole games and seeds.

**Optional diagnostic: approximate exploitability.** Freeze one team and train a 100,000-game PPO best response against it, starting from the checkpoint's own network for that team. Exploitability = BR-good win rate + BR-evil win rate − 1 [12]. It is a diagnostic only, never a training target or a gate.

**Logging.** `evaluate.py --save-games` writes every self-play game as one JSON line: roles by seat, proposals with leaders, teams and approvals, mission cards and results, the assassination target, the winner and reason, the open slots, and every message in speaking order. The evaluation JSON names the checkpoint, seed and silenced slots. Each training run saves its configuration, metrics per iteration, and the code version and host it ran on.

## 8 Results and Scope

**Results** (the final networks in `comm/`; 3 seeds, 2,000 games per seed and condition, 1,000 per pair in cross-seed play; tables in `results/tables/comm/`, `results/tables/silent_control/` and `results/tables/free_talk/`, figures in `results/figures/`).

| Seeds 0 / 1 / 2 | Silent, frozen baseline | Silent control (+1,689,600 games) | Free talk (+1,689,600 games) | Comm (+1,689,600 games) |
|---|---|---|---|---|
| Good win, same seed | 0.532 / 0.456 / 0.529 | 0.495 / 0.512 / 0.495 | 0.503 / 0.483 / 0.486 | 0.404 / 0.371 / 0.400 |
| Good win, cross-seed (mean) | 0.67 | 0.639 | 0.648 | 0.539 |
| Three successful missions | 0.783 / 0.692 / 0.773 | 0.719 / 0.770 / 0.733 | 0.802 / 0.796 / 0.818 | 0.627 / 0.578 / 0.603 |
| Assassin hits Merlin after three successes | 0.320 / 0.341 / 0.315 | 0.311 / 0.335 / 0.324 | 0.373 / 0.393 / 0.405 | 0.357 / 0.358 / 0.337 |
| Good win with every slot silenced at test time | | | 0.551 / 0.689 / 0.576 | 0.625 / 0.593 / 0.530 |
| Good win with one logic partner | 0.347 / 0.329 / 0.306 | 0.327 / 0.343 / 0.315 | 0.349 / 0.297 / 0.321 | 0.279 / 0.281 / 0.253 |
| Good win with three logic partners | 0.321 / 0.346 / 0.308 | 0.301 / 0.294 / 0.333 | 0.281 / 0.262 / 0.260 | 0.187 / 0.196 / 0.199 |
| Proposals per game | 16.0 / 16.4 / 13.2 | 16.9 / 15.4 / 12.6 | 15.6 / 15.2 / 13.4 | 12.2 / 13.4 / 10.4 |
| Deeds against one's own words, per player and game | | | good 1.19 / 1.09 / 1.18, evil 1.52 / 1.71 / 1.97 | none |

- **Balance (RQ1).** With Comm, good wins less often than without it: 0.39 against 0.50 in the silent control trained from the same start for the same number of games, and 0.54 against 0.64 across seeds (`results/figures/silent_control.png`). The control stays where the frozen baseline is (0.51 before, 0.50 after, as means of the seeds; between 0.43 and 0.55 at every checkpoint of every seed), so the further games, the low-rank adaptation, the games with logic partners and training under the vote guard do not account for the difference. The difference lies mostly in the missions (three successes in 0.60 of the games against 0.74) and a little in the assassination (0.35 against 0.32). The Comm networks with every slot silenced win more often as good than with talk.
- **Talk without the binding leaves the balance where silence has it.** Free talk, the same training without the rule that words bind deeds, ends at 0.49 in same-seed play and 0.65 across seeds, next to the silent control's 0.50 and 0.64. Its mean over the seeds lies between 0.47 and 0.52 at each of the 12 checkpoints that were evaluated, and single seeds between 0.45 and 0.57 (the green line in `results/figures/silent_control.png`; `results/tables/free_talk/by_checkpoint/`). The balance is the same, the play is not: three successful missions in 0.80 of the games against the control's 0.74, and an Assassin who hits Merlin 0.39 of the time against 0.32. The two changes cancel. So the lower good win rate of Comm does not come with the channel, the distillation, the teacher's seats or the anchors, all of which free talk has; it comes with the rule.
- **The shift comes with the rule that words bind deeds, and is there before any learning.** The distilled networks, which do not yet read messages, win as good 0.49 with every slot silenced, 0.50 talking with the binding off and 0.31 talking with it on; training brought 0.31 back to 0.39, not to the control's 0.50. Lifting the binding for one team at a time gives, as means of the seeds, at the start: both teams bound 0.31, only good bound 0.39, only evil bound 0.59, nobody 0.50; with the final networks: 0.39, 0.47, 0.56 and 0.52 (`results/tables/silent_control/binding/`). Bound alone, either team loses about a tenth at the start; with both bound the cost falls on good. With nobody bound the balance is the silent one. Games are shorter under the binding (proposals per game in the table), which fits a reading that was not tested: most of these rules oblige a speaker to approve, and good's silent play rests on rejecting. The final networks were trained under the binding and read the public audit, in which an unbound player's deeds against its words are counted, so their three unbound values are outside their training condition and show a direction only.
- **Free talk is listened to.** Without the binding a message can change play only through those who hear it. When the current mission's messages are replaced by random legal ones, the good players' proposal distributions move by 0.14–0.28 in total variation and their vote distributions by 0.11–0.15 (Comm: 0.09–0.28 and 0.05–0.13), and good wins 0.42 / 0.35 / 0.44 with such messages against 0.52 / 0.49 / 0.52 with the real ones in the same evaluation (`results/tables/free_talk/diagnostics_seed*.json`). 75–78% of Merlin's accusations are right (Comm: 80–87%) and 54–56% of a Servant's. With every slot silenced, which these networks never met in training, the Assassin hits 0.31 / 0.25 / 0.32: as in Comm, his accuracy with talk is higher than without.
- **Without the rule the speakers act against their own words.** In free-talk games every deed against the player's own words was counted (`scripts/word_deed.py`, `results/tables/free_talk/word_deed.json`): 1.1–1.2 per good player and game and 1.5–2.0 per evil player; 35–41% of the good players get through a game without one, and no more than 1.1% of the games have none at all. For the good team the commonest are a vote against one's own reply (1.9–2.1 per game, the four players together) and backing a team that holds a player one called evil (1.3–1.4). The Comm networks do the same when the rule is switched off at test time (good 0.9–1.1, evil 1.7–2.0), and nothing of the kind with the rule on, where it is impossible. So that deeds follow words is the rule's doing: in neither arm was it learned, although every player sees the public count of each seat's deeds against its words. A count is a deed, and one statement can be broken at several votes.
- **The control did not learn to play with logic partners.** A quarter of its training games had them, and its good win rate next to three of them is where the baseline's is (0.33 before and 0.31 after, as means of the seeds). With free talk it fell to 0.27 (0.32 at the end of listening), with Comm to 0.19 (next point).
- **What training changed** (`results/figures/comm_by_checkpoint.png`, `results/tables/comm/by_checkpoint/`; file numbers are iterations of 512 games). Over the 1,536,000 games of anchored talk the share of games with three successful missions rose throughout, from 0.37–0.39 to 0.58–0.63. The Assassin's accuracy rose from 0.25 to about 0.35 within the first 512,000 games and stayed between 0.33 and 0.40. The good win rate changed little after the first 100,000 games; its mean over the last five checkpoints is 0.376 / 0.350 / 0.399. The good win rate with three logic partners fell throughout, from 0.27–0.30 to 0.19–0.20: the agents came to play better with each other and worse next to partners with plain logic.
- **Merlin (RQ3).** 80–87% of Merlin's accusations are right (Servants: 56–70%), and from the statements alone an observer picks him among the four good players 0.47–0.54 of the time (chance is 0.25). He claims Merlin in 20–32% of games, and 74–85% of the players he accuses with that claim are evil. The Assassin hits 0.41–0.45 in games where Merlin is among those who claimed Merlin, and 0.32–0.33 where nobody claimed it.
- **A claim is cheap, and a claimant is not listened to more.** Every role claims Merlin: per game Merlin 0.20–0.32, Percival 0.12–0.25, each Servant 0.09–0.19, Morgana 0.17–0.32, the Assassin 0.11–0.20, so a player who claims Merlin is Merlin in 21–26% of the cases (one in six by chance). A good speaker's suggested team is proposed first by a good leader 0.40–0.47 of the time if the speaker claimed Servant, 0.33–0.46 if Percival and 0.31–0.39 if Merlin; put to the vote, it is approved by the other good players 0.67–0.69, 0.68–0.69 and 0.48–0.53 of the time. No rule makes anyone listen to a claimant, and training did not produce it (`follow_check_seed*.json`, `new_slots_seed*.json`). A claim to be Merlin mostly comes after two failed missions, so the lower approval is not the claim's effect alone.
- **Teams without the speaker are used.** A leader is not on its own proposal in 20% / 21% / 13% of proposals, and 11% / 19% / 12% of the good players' suggestions leave the speaker out. After a failed mission, 78–94% of the messages name its team as a group.
- **The teacher shows roles.** With the final networks the Assassin hits 0.36–0.38 at tables where every seat speaks for itself and 0.40–0.42 where the training teacher speaks for 40% of the seats (5,000 games each; `results/tables/comm/teacher/`). In training games the Assassin's accuracy is therefore higher than in the evaluations above (`results/figures/comm_training_play.png`).
- **Seeds differ.** In the cross-seed matrix good wins 0.40 against its own seed's evil and 0.54 against another seed's, as in the frozen baseline (0.50 and 0.67), in the silent control (0.50 and 0.64) and in free talk (0.51 and 0.65).
- **A good player from another seed is kept off teams, with talk too, and less so only where words bind (RQ2).** One Servant is played by another seed's good network (6 pairs of seeds, 6,000 games each, against 3 reference cells where the same seat is played by the table's own seed; `results/tables/rq2/foreign_servant.json`). In the frozen baseline good then wins 0.38 instead of 0.51, in the silent control 0.36 instead of 0.50, in free talk 0.36 instead of 0.52, in Comm 0.30 instead of 0.39. On the fifth proposal Percival puts the guest on the team 0.38 of the time and the table's own Servant 0.63 in the baseline (control 0.38 and 0.60, free talk 0.36 and 0.63, Comm 0.47 and 0.62); an evil seat is on it 0.32, 0.31, 0.31 and 0.30 of the time, and in the reference cells the two Servants differ by at most 0.03. Clean teams with the guest get fewer approvals from Percival and Merlin on proposals 1–4 than clean teams with the table's own Servant: 0.32 against 0.50, 0.40 against 0.52, 0.38 against 0.55, and 0.40 against 0.54. With the guest left out, more fifth proposals of the table's good players hold an evil player (baseline 0.31 → 0.44, control 0.30 → 0.43, free talk 0.30 → 0.43, Comm 0.35 → 0.42). So silent players read each other's proposals and votes by a convention of their own seed, and neither further training without a channel nor talk that binds nobody changes that: the gap between the two Servants is 0.24, 0.23 and 0.27. In Comm it is 0.15, roughly six tenths of the baseline's. Free talk has the channel, the teacher's seats and the logic partners that Comm has, so the smaller gap in Comm comes with the rule that words bind deeds and not with talk as such. One of the six pairs in Comm shows no gap (table seed 0, guest seed 1); in free talk all six show one (0.21 to 0.34). The test does not tell the guest's words from its deeds.

The checkpoint paths inside the result tables name the local run directories of the training (`runs/comm_v3`, `runs/silent_control`, `runs/free_talk`); `talk/seed<k>/checkpoint_03000.pt` there is `comm/seed<k>/checkpoint.pt` here, and `distill/seed<k>/checkpoint_00000.pt` is the distilled network at the start. In `results/tables/silent_control/by_checkpoint/`, file numbers are the control's iterations: iteration 300 + N has seen as many games as Comm at N iterations of anchored talk, and `start` is the frozen baseline. `results/tables/free_talk/by_checkpoint/` is numbered the same way: 300 is the end of free talk's listening stage and 300 + N its N-th iteration of anchored talk; 12 of the 16 checkpoints of the other two arms were evaluated. The baseline's cross-seed value is from `results/tables/baseline_silent_guard.json`.

**Not done.** A training run with only one team bound (the values above with one team unbound are measurements on networks trained with both bound); free talk without the two anchors, to see whether its talk keeps its meaning; a longer run to see where the arms settle; a version of the foreign-partner test that separates the guest's words from its deeds; a comparison of the training stages one against another; an analysis of human games at the talk table (the site records the games of consenting visitors; none are reported here); a measurement of voice input on phones.

**Scope of conclusions.**
- The answer to RQ1 is tied to the rule that words bind deeds: with it good wins less often, and the same training without it leaves the balance where silent play has it. Both statements hold at 1,689,600 games after the baseline, with the two anchors in place and for three seeds, and the free-talk run was resumed twice where Comm ran in one pass. Why the rule costs good is not established; the reading given above is untested. Talk that binds nobody is also not the readable talk this project asks for (Section 1): its speakers act against their own words.
- Conclusions hold only for the defined slots, value ranges, roles and learned policies. Structured messages are not free discussion; claims about natural language need a separate natural-language experiment.
- Finite-budget self-play is not a Nash equilibrium, and this project measures a learning system without trying to solve for one. Teammates who cannot share private information make the equilibrium harder to find than in two-player zero-sum games.
- The readability of talk is partly imposed and partly learned: the rules fix what a statement means and what it obliges; learning decides what is said. The claim is "readable by construction, strategic by learning", not that reinforcement learning discovered human meaning.

## 9 Language Layer for the Human Test

The policy trained by reinforcement learning is the player; the structured message is its only interface. A language model serves as ears and mouth, decides nothing and needs no Avalon strategy [3] (`scripts/human_test_llm.py`):
- **Human to agents (ears):** a typed or spoken sentence is split into statements (kind, seats, value, the words quoted), and fixed rules check each against the table before it becomes part of a message. Only clear statements are passed on. Hedged ones ("3 seems a bit off") and statements the protocol has no slot for ("1 and 6 are on the same side") are not, and the page says which and why. The visitor sees what the agents will hear before sending it.
- **Agents to human (mouth):** a message is said as a short sentence. The sentence is read back through the ears and used only if it gives the same message; otherwise a fixed template sentence is shown.
- **Voice:** a recording is transcribed and then read like typed text. Recordings are not kept.
- **Models:** `gpt-6.1-terra` with light reasoning effort in both directions and `gpt-transcribe` for speech. Text and audio are sent to the provider, which the page states. Without a key, on an error or past a daily budget the table falls back to a rule-based reader and the template sentences.
- **Checks with these models:** the ears read 26 of 26 test sentences as intended, the final protocol's new statements among them (about 1.4 s each); the mouth's sentence passed the read-back for 30 of 30 messages in Chinese and 8 of 8 in English (about 3.5 s each). These are small checks, not an accuracy estimate.

## Repository Structure

```
.
├── src/                     The code, imported as `src` (scripts and tests run from the repository root)
│   ├── env/                 Rules, game state machine, action space, information-state encoding
│   ├── agents/              Actor–critic policy, random and rule-based players, rule teacher (speech), logic partner
│   ├── comm/                Message protocol: slots, consistency masks, words that bind deeds, observation features
│   ├── training/            Trajectory recording and GAE, PPO update, opponent pool, trainer, best response
│   ├── evaluation/          Paired frozen evaluation, win-rate decomposition, message statistics
│   ├── runner.py            Plays many games in lockstep with batched decisions
│   └── config.py            YAML-backed training configuration
├── baseline/                Frozen silent baseline (Silent): seed0-2 checkpoints (10,000,384 games) with config, metrics and run info
├── comm/                    Comm networks, seed0-2: one pass of the pipeline from the baseline, 1,536,000 games of anchored talk; the networks of Section 8 and of the human test's talk table
├── configs/                 baseline_silent.yaml (Silent), comm.yaml (Comm), pilot_silent.yaml (tests)
├── scripts/                 train.py, run_comm_pipeline.sh, distill_speaker.py, evaluate.py, evaluate_unbound.py, word_deed.py, crossplay.py, blind_merlin.py, foreign_servant.py, comm_diagnostics.py, dialect_probe.py, trace_game.py, free_seat_check.py, analyze_messages.py, best_response.py, exploitability.py, plot_training.py, benchmark.py, human_test*.py (the site)
├── tests/                   Rules, information leakage, observation encoding, GAE, message protocol, message statistics, short training runs
├── web/human_test/          Pages of the human test site
├── results/                 Curated figures and tables
├── references/              Paper PDFs (local only, not tracked)
└── runs/                    Training outputs (local only, not tracked)
```

## Quick Start

Python 3.10 or newer and pip 25.1 or newer; the environment is named after the project on every machine. Dependencies are listed in `pyproject.toml`. On a CUDA machine, install the matching PyTorch build first.

```bash
conda create -y -n avalon-signals --override-channels -c conda-forge python=3.12
conda activate avalon-signals
pip install --group default
pytest                                                     # rules, leakage, protocol, GAE and short training runs
python scripts/benchmark.py --games 2048                   # simulation and update throughput on this machine
python scripts/train.py --config configs/pilot_silent.yaml # 2,048-game pilot
python scripts/train.py --config configs/baseline_silent.yaml --seed 0 1 2
bash scripts/run_comm_pipeline.sh                          # Comm from the frozen baseline: distill, listen, anchored talk
CONTROL=1 TALK_ITERS=3000 bash scripts/run_comm_pipeline.sh  # the same, then the silent control with the same number of games
OUT=runs/free_talk WORD_BINDING=false TALK_ITERS=3000 bash scripts/run_comm_pipeline.sh  # free talk: words do not bind deeds
python scripts/evaluate.py --checkpoint comm/seed0/checkpoint.pt --games 2000 --partners
python scripts/evaluate.py --checkpoint comm/seed0/checkpoint.pt --silence all   # every slot silent
python scripts/evaluate_unbound.py good --checkpoint comm/seed0/checkpoint.pt    # good not bound by its words (all, good, evil)
python scripts/word_deed.py --checkpoint comm/seed0/checkpoint.pt                # rule off: deeds against one's own words, counted
python scripts/crossplay.py comm/seed{0,1,2}/checkpoint.pt                       # 3 x 3 cross-seed matrix
python scripts/trace_game.py --checkpoint comm/seed0/checkpoint.pt --games 300 --out trace.md
python scripts/best_response.py --checkpoint baseline/seed0/checkpoint_19532.pt --side evil   # optional diagnostic
```

- **Outputs:** each run writes `config.yaml`, `metrics.jsonl` (one JSON object per iteration), `run_info.jsonl` and checkpoints (every 20 iterations) to `runs/<name>/seed<k>/`.
- **Changing settings:** override any config key with `--set`, for example `--set ppo.lr=1e-4`.
- **Several seeds:** `--seed 0 1 2` trains the seeds in parallel processes; each writes its console output to `runs/<name>/seed<k>/train.log`. `--threads` sets the torch CPU threads per run (default with several seeds: an even share of the cores).
- **Continuing a run:** `--resume` continues from the run's `latest.pt`, for example after a crash or to extend the budget.
- **Starting from saved weights:** `--init-from` loads network weights only, for warm starts and for branching Comm from the baseline.

**Reference lines.** These come from 3,000 paired games with the default scripted players; trained policies should beat them.

| Matchup (good vs evil) | Good win rate |
|---|---|
| random vs random | ≈ 0.26 |
| rule vs rule | ≈ 0.14 |
| rule vs random | ≈ 0.65 |
| random vs rule | ≈ 0.01 |

### Human test site

`scripts/human_test.py` serves the human test at one address (live at https://ronova.uk). The home page asks
whether the visitor agrees to research use of their data, then offers three entries; pages are bilingual (Chinese
by default, English on request) and live in `web/human_test/`.

- **Silent table** (`/match/?mode=silent`, `scripts/human_test_match.py`): one human and five seats of the frozen
  silent baseline (seed chosen per game; sampled as in evaluation; no communication, no learning).
- **Talk table** (`/match/?mode=talk`): one human and five Comm agents (`comm/seed<k>/checkpoint.pt`, or another
  directory with `--talk-dir`). The human's seat is free (Section 4). The human types, speaks or sets a message
  with buttons (`scripts/human_test_talk.py`); a language model translates in both directions (Section 9;
  `--llm-key` names a local file with `OPENAI_API_KEY=...`, which is never committed).
- **Assassination advisor** (`/analysis/`, `scripts/human_test_analysis.py`): a visitor records an offline human
  game (leaders, teams, votes, Fail counts). After three successes and the Assassin's and Morgana's seats, the
  record is replayed into the exact Assassin observation and each frozen seed reports P(Merlin) per good seat.

```bash
python scripts/human_test.py                               # http://127.0.0.1:8770
python scripts/human_test.py --no-browser                  # behind a tunnel or reverse proxy to port 8770
python scripts/human_test.py --export-analysis out.jsonl   # shared analysis records, then exit
```

Data (git-ignored) goes to `logs/human_test/`. Only data the visitor agreed to share is used for research:
- `match_games.jsonl`: one line per finished match of a consenting visitor; abandoned matches and matches of
  visitors who declined are never written. Fields: `consent_version`, `finished_utc`, `player` (random id per
  browser session), `player_game`, `baseline_seed`, `checkpoint_sha256`, `seed`, `human_seat` (0–5),
  `requested_role`, `human_role`, `human_won`, `seconds`, `human_decisions` and `game` (full record, all roles).
  Matches served by this site carry `"entry": "site"`; earlier lines come from the previous standalone table.
  Talk tables add the messages, the visitor's own words and the name of the language model.
- `speech.jsonl`: one line per translation of a consenting visitor's speech: the words, the statements read from
  them, what was passed on to the agents and what was not. Recordings are not kept.
- `analysis/<id>.json`: one file per analysis record, kept so the visitor can continue it. A record code (cookie,
  enterable on another device) limits each record to its owner; files store only a hash of the code. Only records
  with `"share": true` enter the pooled statistics and `--export-analysis`.

No IP address, name or browser data is stored. Keep these games apart from the automated evaluation: they
measure play against humans, not self-play win rates. Each browser gets its own match table; idle tables expire
after two hours, and at 128 open tables a new visitor replaces one idle for at least ten minutes.

## Compute

The networks are small, so rollouts run on the CPU in worker processes (`workers` in the config; `src/training/workers.py`) and the PPO update runs on the GPU when there is one. Measured on a laptop with a Ryzen 9 8945HX (16 cores) and an RTX 5070 Ti, including evaluation and checkpoints:
- **Silent baseline:** three seeds with 8 workers each take about 2 s per iteration, so the 19,532-iteration baseline takes about 11 h.
- **Comm:** it adds up to 32 speaking decisions per game and a message block of several thousand dimensions to every observation. The pass of the pipeline behind Section 8, three seeds with 5 workers each, took 19 h (distillation 8 min, listening 76 min, 1,536,000 games of anchored talk 17.6 h, about 21 s per iteration of 512 games) and wrote about 21 GB of checkpoints.
- **Silent control:** the 1,689,600 games of Section 8, three seeds with 5 workers each, took 91 min (about 1.7 s per iteration) and wrote 8.4 GB.
- **Free talk:** the 1,689,600 games of Section 8, three seeds with 5 workers each, took about 24 h in two segments (8.8 h for listening and the first 512,000 games of talk, 15.3 h for the other 1,024,000, about 27 s per iteration) and wrote 21 GB.
- **GPU stability:** with NVIDIA driver 581.42 that GPU faulted when several runs updated on it at once. With driver 621.01 six parallel runs had no faults. A run that crashes continues from its latest checkpoint with `--resume`.

## Key References

1. Serrino et al. [Finding Friend and Foe in Multi-Agent Games](https://arxiv.org/abs/1906.02330). NeurIPS 2019.
2. Nakamura. [Is it Percival time yet? A preliminary analysis of Avalon gameplay and strategy](https://sigbovik.org/2017/proceedings.pdf). SIGBOVIK 2017.
3. Light et al. [Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree Search](https://openreview.net/forum?id=gfI9v7AbFg). ICLR 2025.
4. Lan et al. [LLM-Based Agent Society Investigation: Collaboration and Confrontation in Avalon Gameplay](https://aclanthology.org/2024.emnlp-main.7/). EMNLP 2024.
5. Brandizzi et al. [RLupus: Cooperation through Emergent Communication in The Werewolf Social Deduction Game](https://arxiv.org/abs/2106.05018). Intelligenza Artificiale, 2021.
6. Foerster et al. [Learning to Communicate with Deep Multi-Agent Reinforcement Learning](https://arxiv.org/abs/1605.06676). NeurIPS 2016.
7. Cao et al. [Emergent Communication through Negotiation](https://arxiv.org/abs/1804.03980). ICLR 2018.
8. Lowe et al. [On the Pitfalls of Measuring Emergent Communication](https://arxiv.org/abs/1903.05168). AAMAS 2019.
9. Schulman et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
10. Yu et al. [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955). NeurIPS 2022.
11. Carminati et al. [Hidden-Role Games: Equilibrium Concepts and Computation](https://arxiv.org/abs/2308.16017). arXiv 2308.16017v5, 2026.
12. Lanctot et al. [A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning](https://arxiv.org/abs/1711.00832). NeurIPS 2017.
13. Kottur et al. [Natural Language Does Not Emerge 'Naturally' in Multi-Agent Dialog](https://arxiv.org/abs/1706.08502). EMNLP 2017.
14. Lewis et al. [Deal or No Deal? End-to-End Learning of Negotiation Dialogues](https://aclanthology.org/D17-1259/). EMNLP 2017.
15. Lee et al. [Countering Language Drift via Visual Grounding](https://arxiv.org/abs/1909.04499). EMNLP 2019.
16. Lu et al. [Countering Language Drift with Seeded Iterated Learning](https://arxiv.org/abs/2003.12694). ICML 2020.
17. Lazaridou et al. [Multi-agent Communication meets Natural Language: Synergies between Functional and Structural Language Learning](https://arxiv.org/abs/2005.07064). ACL 2020.
18. Lowe et al. [On the interaction between supervision and self-play in emergent communication](https://arxiv.org/abs/2002.01093). ICLR 2020.
19. Jacob et al. [Modeling Strong and Human-Like Gameplay with KL-Regularized Search](https://arxiv.org/abs/2112.07544). ICML 2022.
20. Bakhtin et al. [Mastering the Game of No-Press Diplomacy via Human-Regularized Reinforcement Learning and Planning](https://arxiv.org/abs/2210.05492). ICLR 2023.
21. Meta Fundamental AI Research Diplomacy Team (FAIR). [Human-level play in the game of Diplomacy by combining language models with strategic reasoning](https://www.science.org/doi/10.1126/science.ade9097). Science 378, 1067–1074, 2022.

These are the only works the project cites. Paper PDFs are kept locally and are not redistributed here.

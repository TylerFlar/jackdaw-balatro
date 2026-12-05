# Changelog

All notable changes to jackdaw. The version follows [semantic versioning](https://semver.org): a
major release (1.x → 2.0) can break things, a minor release (1.0 → 1.1) adds without breaking, and
a patch release only fixes them.

## Unreleased

## [1.3.0] - 2026-12-04

The engine plays the same runs as 1.2.0, with the same observations, masks, action tables
(action space 3), snapshots and state hashes: every run 1.2.0 plays, 1.3.0 plays the same way.
What it adds is a way to write one section of the state back, so an edited copy of a run costs
about what that section does rather than a whole snapshot's round trip.

### Added

- **`Game.replace_view` writes one section of the state back** (#88), the inverse of
  `Game.view` ([api](docs/api.md#writing-a-section-back)). `replace_view(name, value)` is
  `replace_state` of the snapshot with that section replaced (the same checks, the same runtime
  kept, the same `state_hash` after), without the snapshot's round trip, so an edited copy costs
  about what the section does: on a 42 KB snapshot, 4 µs for `current_round`, 11 µs for
  `hands` and 66 µs for the hand, where the round trip took 1.9 ms. `replace_views({name:
  value})` writes several at once, for edits that only hold together, such as a card moved from
  the deck to the hand. The names are `view`'s: the snapshot's top-level keys, the areas and
  `last_score`. `jackdaw.core.Game.view` is public now (plain data); the native module's `view`,
  `replace_view` and `replace_views` give and take JSON text. In Rust: `Game::replace_views`,
  `snapshot::replace_views`, and `Game::replace_state`, which moved there from the native module.

### Changed

- `replace_state`'s error for a snapshot at another phase names the path, as the snapshot's
  other errors do: `snapshot: $.phase: the snapshot is at shop, the run at selecting_hand`.

## [1.2.0] - 2026-11-30

The engine plays the same runs as 1.1.0, with the same observations, masks, action tables
(action space 3), snapshots and state hashes: every run 1.1.0 plays, 1.2.0 plays the same way,
and every ended episode Jackdaw Arena publishes replays with it to its recorded final state. What
it adds is a record of what a discard and a round's end show.

### Added

- **What a discard did, and what a round pays, for replays** (#86). With `record_scoring` on, as
  for `last_play`, two more steps are recorded as the game shows them
  ([api](docs/api.md#what-a-discard-did-and-what-a-round-pays)):
  - `Game.last_discard`: a discard's events in the order
    `G.FUNCS.discard_cards_from_highlighted` shows them (state_events.lua:379-448): each
    joker's message on the joker ("$3" from Trading Card, Mail-In Rebate and Faceless Joker;
    Green Joker's "-1 Mult"; Hit the Road's and Yorick's new x mult; Ramen's "-X0.01 Mult" or
    "Eaten!"; "Upgrade!" from Castle and Burnt Joker), a Purple Seal's "+1 Tarot", and the cards
    destroyed rather than discarded (Trading Card's). The Hook's discard is recorded too, with
    `hook` set.
  - `Game.last_cash_out`: the rows of the cash-out screen as `G.FUNCS.evaluate_round` lists them
    (state_events.lua:1135-1208): the blind's reward (none when a stake takes it away, as Red
    Stake does the Small Blind's, or when Mr. Bones saved the run), the hands and discards left,
    each joker's and tag's money, the interest, and their total, the Cash Out button's money.

  Recording still changes nothing: the run, its snapshot and hash, the observations and the
  masks are the same either way, and every run plays as in 1.1.0. In Rust:
  `Game::last_discard`, `Game::last_cash_out`, `DiscardTrace` and `CashOutTrace`.

## [1.1.0] - 2026-11-30

The observations, masks, action tables (action space 3) and snapshot schema are 1.0.0's. One rule
changes: a run where Ceremonial Dagger or Madness slices a joker that changes the hand size
(Juggler, Troubadour, Turtle Bean, Merry Andy, Stuntman) deals that blind's first hand with the
new hand size, as the game does, so it plays differently from 1.0.0 from there on, and a tape
recorded with 1.0.0 through such a slice may not replay to its final state. Every other run plays
as in 1.0.0.

### Added

- **`Game.view` reads every top-level section of the snapshot** (#83): `game`, `run`,
  `round_resets`, `current_round`, `round_bonus`, `modifiers`, `starting_params`, `sets`,
  `consumeable_usage`, `rng`, `sim`, `areas`, `phase` and `schema`, as well as the areas,
  `blind`, `hands`, `pack`, `tags` and `last_score` it already read. Each is the JSON the
  snapshot holds under that key (`tags` still lists the tags' keys), without exporting the
  cards of every area: reading `sets` no longer costs a 40 KB snapshot.

### Fixed

- **A joker that Ceremonial Dagger or Madness slices gives back its hand size before the
  round's deal** (#84), as in the game: a sliced Juggler now deals 8 cards, not 9.

## [1.0.0] - 2026-11-29

The first stable release. The engine plays the same runs as 0.4.1, with the same observations,
masks, action tables (action space 3), snapshots and state hashes: every run 0.4.1 plays, 1.0.0
plays the same way, and every ended episode Jackdaw Arena publishes replays with it to its recorded
final state.

### Changed

- **The version follows semantic versioning's stable rules.** A release that breaks something (an
  action-version change, an observation change, a change to the Python or Rust API) bumps the
  major version; one that adds without breaking bumps the minor version; one of fixes only bumps
  the patch version. Until now, a 0.x minor release could break things.

## [0.4.1] - 2026-11-29

The engine plays the same runs as 0.4.0, with the same observations, masks and action tables:
nothing here reaches a snapshot, a state hash or the observation encoder, and every ended episode
Jackdaw Arena publishes replays with it to its recorded final state. What changes is the player's
view, in two places where the game shows more than it did, the game built from it, and a way for
agents to fill in its hidden cards themselves.

### Added

- **Filling in the hidden cards of a game built from the view** (#77). An agent that keeps its
  own idea of the face-down cards sets them: `Game.from_player_view(view, shadow, fill=...)`
  sets the face-down cards it names, by their ids in the view, to the deck view entries it
  gives, instead of stand-ins drawn at random, and the others get stand-ins around them.
  `Game.hidden_cards` lists each face-down card the view hides, with what it can be as far as
  the view says (`fits`: for `A♦ K♣ ?? ?? ?? 8♦ 7♥ 2♠` sorted by rank, the 20 remaining cards
  between K♣ and 8♦) and what the game holds there. The fill is checked against the view: a
  card the deck view doesn't count as remaining (or one more of it than it counts) raises
  `ValueError`, and so, in a hand in the order its last draw or sort left, does a card out of
  its place or one that leaves another face-down card nothing that fits.
  `ViewTracker.update(view, fill=...)` and `BalatroGymnasiumEnv.view_game(fill=...)` take one
  too, and their next games keep it. Without a fill nothing changes. In Rust:
  `rebuild::from_player_view_filled`, `Fill` and `Rebuilt::hidden`
  ([api](docs/api.md#filling-in-the-hidden-cards)).

### Fixed

- **A face-down card a Tarot changes shows in the player view** (#75). A Tarot that changes
  cards (Strength, the suit and enhancement Tarots, Death) turns each one over before the change
  and back after it (`Card:use_consumeable`, card.lua:1106-1109 and 1146-1149), as Sigil and
  Ouija do the whole hand (1227-1230 and 1258-1261). A face-down card shows its face meanwhile,
  without leaving its place, and its first flip clears `ability.wheel_flipped` (4119), so the
  game's deck view counts it as seen. The engine left the flips out, since nothing between them
  reads the card's facing, and with them those two effects: `player_view` kept the card hidden,
  and its deck counted it as remaining, under its new face. Now the view shows the card with
  every field, still `face_down`, while it stays in the hand; the deck counts it as seen; and
  `Game.from_player_view` takes it as shown. Cryptid's copies of a card dealt face down carry its
  `wheel_flipped`, as `copy_card` copies it (common_events.lua:2161-2167): they join the hand
  face up and count as remaining, as in the game. None of it reaches a snapshot, the state hash,
  the observation or the action masks.
- **The player view's deck gives a Stone Card's suit** (#76). The game's deck view puts every card
  in the row of its suit, a Stone Card's too, at the row's end (UI_definitions.lua:3245-3247):
  its suit shows, its rank doesn't. `player_view` gave a Stone `suit: null` there; now it gives
  its suit, with `front` and `rank` still `null`, and lists it at the end of its suit's cards.
  `Game.from_player_view` keeps the suit, and a Stone the shadow knows keeps its rank too. A
  Stone in the hand, whose face shows no suit, is one of the deck view's (the shadow's, where it
  can be). A view from an earlier jackdaw, without the suits, builds as before.
- **`Game.from_player_view` keeps a moved face-down card's stand-in** (#74). Every draw sorts the
  hand, so a face-down card's place among the others shows its rank range, and the rebuild gave
  each run of face-down cards stand-ins that fit, in sort order. It took the hand to be in order
  whenever its face-up cards were, so after the player swapped two face-down cards, or moved one
  past a face-up card, it sorted their stand-ins back: the rebuilt game undid the move, and an
  agent planning on `view_game()` saw the same hand after every swap. A move shows in the
  shadow, which made it too, so now the places count only while the shadow's hand is in order
  as well. Otherwise each card the shadow knows keeps its stand-in wherever it went.

## [0.4.0] - 2026-11-27

The engine plays the same runs as 0.3.2, with the same observations: every ended episode
Jackdaw Arena publishes replays with it to its recorded final state. What changes is the action
space, version 3: two moves the game allows that the envs didn't. A policy trained on version 2
now meets table entries it never saw: retrain or fine-tune it.

### Changed

- **Aura is used on a card the policy picks** (#69). Aura takes one hand card, and only one
  without an edition (`Card:can_use_consumeable`, card.lua:1544-1546), but its config has no
  `max_highlighted`, and the envs gave it no card: `get_consumable_target_info` returned
  `(0, 0, False)`, so the tables listed Aura once, without a selection, and the edition went on
  the engine's choice, the first card without one. A factored action naming the card was refused
  as not offered. Now `get_consumable_target_info` gives `(1, 1, True)`, and the Gym tables
  (`BalatroGymnasiumEnv`, `BalatroVectorEnv`, and the generic path's) list Aura on each hand
  card without an edition, used from the tray or picked from a Spectral pack, as they list The
  Tower on each card. A factored action naming one is offered; one without a `card_target`
  isn't anymore, as for The Tower (`factored_to_engine_action` still gives it the engine's
  default). Against the Cerulean Bell Aura's one card is the forced card, as before. An agent
  that picks a consumable's cards from `get_consumable_target_info` alone should leave out
  Aura's editioned ones: `get_valid_target_cards(card, game.hand)` lists the cards it takes.
  `smart_agent`, `RandomAgent` and the lockstep's random policy do.
- **The free-move cap counts a drag once** (#70). A swap moves a card one place, so a hand of
  eight could take 28 swaps to put in order, and the cap of 10 in a row left some orders out of
  reach before a play, orders a player makes by dragging cards. The game carries a dragged card
  past one neighbour at a time (`CardArea:align_cards` sorts the area by position every frame,
  cardarea.lua:448, 463 and 528), and the swaps are those steps: a swap that moves on the card
  the last swap moved, the same way, is part of its drag and doesn't count again, and at the cap
  the mask still offers it. A sort counts once, and a swap back is a new drag, so the cap still
  ends a stall. The default of 10 puts up to eleven cards in any order. Every env counts the
  same way (`BalatroEnvironment`, `BalatroGymnasiumEnv`, `BalatroVectorEnv`); in Rust,
  `jackdaw_env::env::FreeMoves` and `ActionMask::forbid_free_moves_but`.
- `ACTION_VERSION` is 3 ([rl-guide](docs/rl-guide.md#saving-a-policy-the-action-version)).
- In Rust, `ActionTable::enumerate_with` and `gym::offers_with` take which hand cards each
  consumable takes (`jackdaw_env::action::takes_card`).
- The training demo in `examples/` is retrained on action space 3, since `evaluate_agents.py`
  refuses a model of another version: its greedy policy beats 4.73 blinds per run on the test
  seeds, up from 4.52, and wins one of them (#72).

## [0.3.2] - 2026-11-22

The engine plays the same runs as 0.3.1, with the same observations, masks and action tables:
nothing added here reaches a snapshot or a state hash. What's new is for agents that plan on
the player's view: a game built from it, and what a face-down joker still shows.

### Added

- **A game built from the player's view.** `Game.from_player_view(view, shadow=None, *,
  seed=None)` returns a `Game` whose every field a player sees is the view's and whose hidden
  parts are stand-ins: the RNG and seed, the draw pile's order (the view has it as a multiset),
  the cards dealt face down (taken from the cards the deck view counts as remaining, each
  fitting where it sits in the hand that every draw sorts, and left face down), a Stone Card's
  rank and suit. Its own view is the one it was built from, card ids
  aside, and it offers the same legal actions and gives the same observation as the run. The
  `shadow`, a game built from an earlier view and stepped with the agent's action since, carries
  what the agent knows from its own actions and no view lists: the consumables it used, the
  cards it played this ante (The Pillar), the sort it chose. Where the shadow's own rolls went
  otherwise than the run's (the draws, a shop, a boss, a Glass Card), the view's outcome
  replaces them, and the jokers seen, the bosses met, Gros Michel's extinction and the
  per-round hands and discards follow. Sort ids follow the view's card ids (`Game.view_ids`);
  `seed` gives other stand-ins. `ViewTracker` keeps the shadow across a run (`update(view)`,
  `step(action)`, with factored or engine actions), and `BalatroGymnasiumEnv.view_game()`
  keeps one fed with the env's steps, as Jackdaw Arena's `ArenaEnv.view_game()` does, so an
  agent that searches or simulates runs the same code on both. In Rust:
  `jackdaw_core::rebuild` ([api](docs/api.md#a-game-from-the-view); #66).
- **What a face-down joker still shows.** The view's cards have `shape`, the card's size where
  it isn't the standard one (`"half"`, `"photograph"`, `"square"`, `"wee"`: Half Joker,
  Photograph, Square Joker and Wee Joker, card.lua:237-257), and `sellable`, whether its sell
  button is active (a joker that isn't eternal, or a consumable; card.lua:1649). Both show face
  down, as in the game: the back has the card's size, and the sell button shows whichever way
  the card faces. Under Amber Acorn they place those four jokers and the eternal ones; on a
  face-up card `sellable` repeats the eternal sticker (#65).
- The view's `current_round.cash_out`: what the Cash Out button pays at round evaluation, as the
  screen shows it (0 elsewhere).
- `jackdaw_core::legal::can_sell`: the sell rule the legal actions, the action mask and the view
  share.

## [0.3.1] - 2026-11-19

The engine plays the same runs as 0.3.0, with the same observations, masks and action tables:
nothing added here reaches a snapshot or a state hash. What's new is for agents that decide on
actions rather than table indices, and see the game as a player does.

### Added

- **Actions the table doesn't hold.** `BalatroGymnasiumEnv.step_factored(action)` takes a
  factored action instead of an index, and `offers(action)` says whether the env offers it:
  whether the table holds it, or would if it held every legal action rather than a sample (with
  8 hand cards a table holds 200 of the 218 plays, and of the 218 discards). It steps as the
  index naming the action would, and the sampler draws the next table as after it, so a seed and
  a list of actions, each given either way, replay the same episode. Also on `_core.GymEnv`
  (`offers`, `step_factored`, `step_factored_into`) and in Rust (`GymEnv::offers`,
  `step_factored`, `step_factored_or_cut`, `jackdaw_env::gym::offers`). `ACTION_VERSION` stays
  at 2: the table is unchanged ([rl-guide](docs/rl-guide.md#actions-the-table-doesnt-hold);
  jackdaw-arena#18).
- **What a player sees, as data.** `Game.player_view(key)` and `BalatroGymnasiumEnv.player_view()`
  return the state a player sees (`jackdaw.player_view/1`): every hand card, joker and
  consumable with no cap, the shop and the pack, the deck as the deck view shows it (a multiset,
  counting the cards dealt face down as remaining, as the game does), the blinds, hand levels,
  money and the rest, and with `record_scoring` on the last hand's scoring events. Face-down
  cards keep their id and their place and show nothing else; there is no seed, RNG state or
  anything not shown yet. Cards are named by ids keyed from a secret (the episode's sampler seed
  in the envs): an id stays the same while a player can follow the card and changes when they
  lose track of it, so it gives no identity away, as a sort id would
  ([api](docs/api.md#what-a-player-sees); #61).
- **Shaking jokers.** The view's `shaking` marks a joker whose effect is ready, as the game shakes
  it (`juice_card_until`): Trading Card until the round's first discard, DNA until its first
  hand, Loyalty Card before the hand that gives the x mult, Invisible Joker once it has waited
  its rounds. It shows face down too. Like the game's own save, snapshots don't keep it (#62).
- `BalatroGymnasiumEnv.record_scoring` (and `_core.GymEnv`'s): every run records how its hands
  score, for the view's `last_play`.

## [0.3.0] - 2026-11-15

The engine plays the same runs as 0.2.7, with the same masks and action tables: every ended
episode Jackdaw Arena publishes replays with it to its recorded final state. What changes is the
observation: 0.2.7's opt-in player view is now the only one. That breaks code that passes
`player_view=`, and gives a policy trained on the old default inputs it didn't train on.

### Changed

- **The observation is the player's view, and the only one.** 0.2.7 offered it as `player_view=True`; every env and encoder now gives it, and the setting is gone: `player_view=` on the envs, the encoders, `Game.observation_buffer` and the `_core` bindings, and `EnvConfig::player_view` and `Encoder::with_player_view`, `player_view` and `set_player_view` in Rust. Compared with 0.2.7's default, four features change, and only where the player can't see a card ([rl-guide](docs/rl-guide.md#player-view)). The discard histogram (`global[159:211]`) is blank in a round that can deal face down and leaves out Stones. The draw outs (`global[230:232]`) count over the cards the player can't see: the deck, the face-down hand cards and, in such a round, the discard pile. A Stone's base doesn't show in its row, the draw proximity or the High Card pick. The play count (column 11) is 0. The layout, the masks and the action tables don't change (`ACTION_VERSION` stays at 2). A policy trained on the old default may play differently: retrain it, or keep it with 0.2.7.

## [0.2.7] - 2026-11-14

The engine plays the same runs as 0.2.6, with the same masks and action tables and, by default,
the same observations: every ended episode Jackdaw Arena publishes replays with it to its
recorded final state. What's new is an opt-in player view of the observation.

### Added

- `player_view=True` on the envs and encoders (`EnvConfig::player_view`, `Encoder::with_player_view` in Rust): an observation that leaves out card identities the player hasn't seen. It hides the cards discarded face down (`global[159:211]`), counts the draw outs over the cards the player can't see (`global[230:232]`), hides a Stone card's base rank and suit (its row, the draw features and the High Card pick) and zeroes the per-card play count (column 11). The default observation is unchanged ([rl-guide](docs/rl-guide.md#player-view)).

## [0.2.6] - 2026-11-11

The engine plays the same runs as 0.2.5, with the same observations, masks and action tables:
every ended episode Jackdaw Arena publishes replays with it to its recorded final state. What's
new is the default selection of a Tarot or Spectral against the Cerulean Bell.

### Fixed

- Against the Cerulean Bell, the default selection of a Tarot or Spectral used on cards holds
  the forced card: the targets `Game.legal_actions()` lists, and the ones a `UseConsumable`
  without a `card_target` gets. For a card that takes a range of cards (Strength, The Sun) it
  was hand card 0. Unless that was the forced card, the use worked on both cards, since the
  engine highlights the forced card in any case, and a `LiveAdapter` vetoed the request (B02),
  so its legal list had no use for such a card. The default is now the forced card alone.
  Cards that take an exact count (The Tower, Death) already held it. Nothing changes without a
  forced card, or in the Gym action table, which names its selections.

## [0.2.5] - 2026-11-11

The engine plays the same runs as 0.2.4, with the same observations: every ended episode
Jackdaw Arena publishes replays with it to its recorded final state. What's new is a fix to the
Gym action table against the Cerulean Bell. An env's tables are 0.2.4's up to its first hand
in that blind with a Tarot or Spectral that takes cards.

### Fixed

- Against the Cerulean Bell, the Gym action table (`BalatroGymnasiumEnv`, `BalatroVectorEnv`)
  offers a Tarot or Spectral used on cards only with selections that hold the forced card, as
  it does plays and discards. A use highlights the forced card as well as the selection, so
  The Tower on another card, or Strength or Death on two others, was one card too many: taking
  it ended the episode as refused (`info["balatro/refused"]`), or raised `IllegalActionError`
  with `on_refusal="raise"`. A selection with room for the forced card was the same use as the
  one that names it, listed twice, and a `LiveAdapter` vetoed it (B02). In such a hand the table
  drops those selections, so the entries after them sit at lower indices, and an env's sampler
  may draw differently from then on. Up to an env's first such hand its tables are unchanged.
  `ACTION_VERSION` stays at 2
  ([docs/rl-guide.md](docs/rl-guide.md#saving-a-policy-the-action-version)).
- The Python action table's sampler rejects a draw as the Rust one does. It never did, so the
  two tables could keep different subsamples (about one draw in 10^17).
- `RandomAgent` includes the forced card when it picks the cards for a Tarot or Spectral
  against the Cerulean Bell. It could pick a selection the engine refuses.

## [0.2.4] - 2026-11-09

The engine plays the same runs as 0.2.3, with the same observations, masks and actions: every
ended episode Jackdaw Arena publishes replays with it to its recorded final state. What's new is
for analysis: the range of a play that rolls, and setters for what-if boards.

### Added

- `Game.preview_play(cards, rolls="low" | "high")`: the play scored with every chance check
  failing unless certain, or every one succeeding (Lucky and Glass Cards, Misprint at its minimum
  or maximum, Space Joker, 8 Ball, Bloodstone and the other chance jokers), so the lowest and
  highest score a play can give. Behind it, `Game.roll_bound`: a mode a clone carries and
  `replace_state` keeps, outside the snapshot and `state_hash`. It also bounds The Wheel of
  Fortune and The Wheel's face-down draws; card, pack and edition choices still draw from the
  RNG. With it unset the engine rolls exactly as before.
- Analysis setters next to `debug_set`, each the board `replace_state` gives for the matching
  edited snapshot, without the snapshot's round trip: `Game.debug_set_hand(sort_ids)` (a hand
  from the hand and the deck), `Game.debug_set_blind_disabled(disabled)` and
  `Game.debug_clear_forced_selection()` (Cerulean Bell) ([docs/api.md](docs/api.md)).

### Fixed

- `BalatroVectorEnv`'s idle threads sleep after polling for 100 µs, as documented: a thread
  that had taken part in a step polled for twice as long first.
- `BalatroVectorEnv(num_threads=0)` honours `RAYON_NUM_THREADS` again, as it did up to 0.2.2
  (on a rayon pool); unset, it is one thread per core.

## [0.2.3] - 2026-11-03

The engine plays the same runs as 0.2.2, with the same observations, masks and actions: every
ended Jackdaw Arena episode replays with it to its recorded final state. What's new is speed.

### Added

- `BalatroGymnasiumEnv(copy=False)`: the observation's arrays and `info["action_mask"]` are views
  of buffers the env owns, overwritten in place by the next `reset` or `step`, as with
  `BalatroVectorEnv(copy=False)`. The same values, without allocating them each step. The
  default (`copy=True`) is unchanged; keep it under a wrapper that holds on to an episode's last
  observation across the reset, such as SB3's `DummyVecEnv`
  ([docs/rl-guide.md](docs/rl-guide.md)).

### Changed

- The engine and the environments run faster: the Rust env steps about 1.8 times as fast,
  `BalatroGymnasiumEnv` about 1.25 times, and a new run starts a quarter faster. A seed plays
  the same run, with the same observations, masks and action tables.
- Importing a snapshot fails when two of its cards share a sort id, when its `next_sort_id`
  isn't above every card's, or when a sort id reaches 2^24 (a run hands out far fewer).
- `BalatroVectorEnv` spends less time in Python per step (its per-env results come from Rust in
  their final dtypes), and `BalatroGymnasiumEnv` on the Rust engine too (the observation and
  the action mask come in one buffer). What they return is unchanged.
- `BalatroVectorEnv` steps its envs on its own thread pool instead of rayon's: with 4 threads,
  1.4 (256 envs) to 2.3 (16 envs) times as many env-steps per second. `num_threads` counts the
  calling thread, which now steps envs too, and idle threads sleep after 100 µs. The results
  are the same for any thread count.
- The release wheels for Linux x86_64, macOS arm64 and Windows x64 are built with
  profile-guided optimisation, which makes their steps 10 to 15% faster. Their results are
  unchanged. `scripts/pgo.sh build` builds such a wheel locally.

## [0.2.2] - 2026-10-25

The engine plays the same runs as 0.2.1, with the same observations and actions. What's new is
a record of how each hand scored.

### Added

- How a hand scored: with `Game.record_scoring` on, `Game.last_play` gives the step's play event
  by event. That covers each card's, edition's and joker's chips and mult, retriggers, the boss's
  changes and destroyed cards, with the hand's chips and mult after each
  ([docs/api.md](docs/api.md#how-a-hand-scored)). Recording changes nothing: a seed plays the
  same run, with the same observations and actions.

## [0.2.1] - 2026-10-24

Documentation only: the engine, the environments and the API are unchanged, so a seed plays the
same run as in 0.2.0, with the same observations and actions.

### Documentation

- [Jackdaw Arena](https://arena.tylerflar.com), a hosted, verifiable benchmark for jackdaw
  agents: a README section and a docs page on evaluating an agent and verifying its episodes.
- Install from `main`, which only moves at a release, or from a release tag. `dev` is now the
  default branch, where pull requests go.

## [0.2.0] - 2026-10-23

The game engine is now written in Rust and runs in process through the `jackdaw._core`
extension. It follows Balatro 1.0.1o's Lua source function by function, down to the RNG, and
was checked against the game in lockstep through BalatroBot. The engine runs about 100 times
faster than 0.1's Python engine and the environments 15 to 30 times faster, and many of its
rules changed (below), so a seed doesn't play the same run as in 0.1.

### Breaking changes

- **The Python engine is gone.** `jackdaw.engine` keeps only the action types
  (`jackdaw.engine.actions`) and the data tables. The game is `jackdaw.core.Game`, with read-only
  views instead of the mutable state dict.
- **`info["raw_state"]` is now `info["game"]`**, a live `jackdaw.core.Game` (read it at once or
  keep `.freeze()`); likewise `Transition.game` and `adapter.game`.
- **The action space (version 2).** Two action types are added, 21 `RerollBoss` and 22
  `BuyAndUse` (ids 0-20 keep their meaning; a policy with one output per type needs two more).
  The jokers can be reordered at every decision point, as the game's drag and drop allows. At
  most 10 free moves (swaps and sorts) in a row by default (`max_free_moves`). Policies trained
  on 0.1 need retraining: `jackdaw.env.ACTION_VERSION` (2) numbers the action space from now on.
- **Refused actions end the episode.** An action the masks allow but the engine refuses (an env
  bug) truncates the episode, with the reason in `info["refused"]` / `info["balatro/refused"]`.
  `BalatroGymnasiumEnv` used to raise; `on_refusal="raise"` keeps that.
- **The Gym action table's sampler** (when a state has more than 500 actions, or more than 200
  card selections for one action) is a seeded xoshiro256** instead of numpy's generator.
- **Installing from source needs a Rust toolchain** (installing from git builds the extension).
- **`BridgeAdapter` over a live backend is `LiveAdapter`**: a lockstep with a shadow run, whose
  observations and masks come from the shadow.

### Rules

115 differences from the game are fixed (a few only in state no rule reads). They were found by
auditing every gameplay function, branch and RNG call of the Lua source, and by lockstep runs
against the live game. Among them:

- Decks: the Green Deck's economy, the Magic and Ghost Decks' starting consumables, the Anaglyph
  Deck's Double Tag.
- Challenges: starting jokers and consumables, pinned jokers, every rule (`chips_dollar_cap`,
  `flipped_cards`, `inflation`, ...), and the bans in the boss, tag and voucher pools.
- Blinds: `Blind:disable` in full (Chicot, Luchador, Verdant Leaf), The Ox, Amber Acorn, Crimson
  Heart, The Manacle, the boss reset at defeat, and the debuff checks after cards change.
- Jokers: Blueprint and Brainstorm's copy rules, Satellite, Bull and Bootstraps, Mime, Hologram,
  8 Ball, Hallucination, Ceremonial Dagger, Madness, Riff-raff, Mr. Bones, Joker Stencil and the
  other per-frame values.
- Consumables and cards: editions through `set_edition` and `set_cost`, Ectoplasm, Ankh, copies,
  sticker eligibility, playing-card prices, hand visibility, card order in the deck and the
  hand, `SortHand`.
- Tags, the shop and vouchers: Orbital, Boss, Coupon and pack tags, Overstock, the shop's
  purchase counts, Negative cards at full slots.
- The RNG: LuaJIT's NaN handling, exact `%.13f` and `%.14g` ties, and the order the game's own
  LuaJIT visits the poker hands in.

### Added

- `jackdaw.core.Game`: `legal_actions(Legality.VANILLA | BALATROBOT)`, `check`, `preview_play`,
  `scoring_cards`, `clone`, `to_dict` / `from_dict` (the `jackdaw.snapshot/1` schema),
  `state_hash`, `replace_state`, `bot_view`, `bot_request` and the debug operations; `GameBuilder`
  builds a run in a chosen state.
- `BalatroVectorEnv`: many Gym envs stepped together in Rust, with the built-in rewards computed
  in Rust, `AutoresetMode.NEXT_STEP` or `SAME_STEP`, and partial resets
  (`options={"reset_mask": ...}`).
- `max_free_moves`, `on_refusal` and `action_version` on every env.
- BalatroBot v1.5.2's API on the simulator: `jackdaw serve`, `SimBackend`, and the BALATROBOT
  legality that keeps only what the live bot executes.
- `LiveAdapter`, `jackdaw lockstep` and `jackdaw lockstep replay`, with the deviation catalog for
  the live game's Steamodded and BalatroBot differences; `jackdaw validate` runs on the lockstep.
- A MaskablePPO training demo in `examples/`, with its results.
- Wheels for Linux, macOS and Windows (CPython 3.12+, abi3), built on release tags.

### Performance

| | 0.1 (Python) | 0.2 (Rust) |
|---|---:|---:|
| A new run | 327 µs | 4 µs |
| A play | 124 µs | 1.0 µs |
| Cash out and shop | 326 µs | 2.2 µs |
| A reroll | 153 µs | 1.1 µs |
| Copying a run | 563 µs | 0.3 µs |
| `BalatroEnvironment` | 10-12K steps/s | 155K steps/s |
| `BalatroGymnasiumEnv` | 5.4K steps/s | 180K steps/s |
| `BalatroVectorEnv`, 8 threads | | 1.1M steps/s |

## [0.1.0]

The first version: the engine in Python.

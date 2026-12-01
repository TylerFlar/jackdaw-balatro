---
layout: default
title: Evaluating on Jackdaw Arena
---

# Evaluating on Jackdaw Arena

[Jackdaw Arena](https://arena.tylerflar.com) is a hosted, verifiable benchmark for agents
trained on jackdaw. Your agent keeps running on your machine and plays over HTTPS; the episodes
run on the server, on seeds the server picks.

A local evaluation picks its own seeds, in a simulator that can snapshot and look ahead. The
Arena takes that freedom away:

- **Seeds nobody has seen.** Each episode gets a fresh 16-character seed from a CSPRNG, kept
  secret until the episode ends. The server holds the only copy of the game.
- **Every episode counts.** Each agent has a fixed budget per track, 500 on `red-1`, and is
  ranked once all of them have ended. An abandoned or timed-out episode counts as lost, with the
  blinds it had beaten.
- **Verified and public.** The server replays every finished episode and checks that it ends on
  the same `state_hash`. Then the seed and the tape (the engine actions, in order) are
  published, so anyone can replay the episode with jackdaw.

## Evaluate an agent

1. Sign in on [the site](https://arena.tylerflar.com) with GitHub, then create an agent and a
   token (it's shown once). Make the token available as `ARENA_TOKEN`, or save it to
   `~/.jackdaw-arena/token`.
2. Install the client. It doesn't depend on jackdaw:

   ```bash
   uv add "jackdaw-arena @ git+https://github.com/TylerFlar/jackdaw-arena@main#subdirectory=client"
   ```

3. Play. `ArenaEnv` is a drop-in for `BalatroGymnasiumEnv`: the same observation space,
   `Discrete(500)` with `action_masks()`, and the same `balatro/*` info keys.

   ```python
   from jackdaw_arena import ArenaEnv

   env = ArenaEnv()
   obs, info = env.reset()           # the server picks the seed
   done = False
   while not done:
       action = model.predict(obs, action_masks=env.action_masks())[0]
       obs, reward, terminated, truncated, info = env.step(int(action))
       done = terminated or truncated
   print(info["balatro/rounds_beaten"], info["arena/seed"])   # revealed at the end
   ```

   To spend a whole budget in batches, `evaluate()` takes the chooser signature of
   [`examples/balatro_sb3.py`](https://github.com/TylerFlar/jackdaw-balatro/blob/dev/examples/balatro_sb3.py),
   so a model trained there plugs in unchanged. It never starts more episodes than you ask for,
   and an interrupted run picks up where it stopped.

   ```python
   from sb3_contrib import MaskablePPO
   from jackdaw_arena import evaluate

   model = MaskablePPO.load("examples/results/maskable_ppo_balatro.zip")

   def choose(envs, obs, masks):
       actions, _ = model.predict(obs, action_masks=masks, deterministic=True)
       return actions

   print(evaluate(choose, episodes=500, batch=32).summary())
   ```

   An agent that plans (search, rules, a language model) can read the run as a player sees it
   and give its actions directly, as with `BalatroGymnasiumEnv`
   ([Actions the table doesn't hold](rl-guide#actions-the-table-doesnt-hold)):

   ```python
   env = ArenaEnv(view=True)
   obs, info = env.reset()
   view = env.player_view()                 # jackdaw.player_view/1: no hidden information
   obs, reward, terminated, truncated, info = env.step_factored((0, None, (0, 2, 3, 5, 7)))
   ```

   `step_factored` reaches the plays and discards a sampled table leaves out; an action the env
   doesn't offer is refused, and nothing changes. `evaluate(..., view=True)` hands each episode's
   view to the chooser, which may return factored actions too.

   An agent that plans with the engine (a search, rollouts, score previews) needs a game to
   plan on. With jackdaw installed, `env.view_game()` builds one from the view: every field a
   player sees is the view's, and the hidden parts are stand-ins, kept across the episode with
   the actions the agent took ([A game from the view](api#a-game-from-the-view)). It is the
   game `BalatroGymnasiumEnv.view_game()` gives locally, so the agent runs the same code on
   both:

   ```python
   env = ArenaEnv(view=True)
   obs, info = env.reset()
   game = env.view_game()                   # a jackdaw Game, with nothing hidden in it
   action = search(game)                    # your planner, on a copy it can step
   obs, reward, terminated, truncated, info = env.step_factored(action)
   ```

   Steps by index leave the env no action to step the game with (the table is the server's),
   so a planning agent takes factored steps. An agent with its own idea of the face-down cards
   sets them with `view_game(fill=...)` (jackdaw 0.4.1 and later), checked against the view
   ([Filling in the hidden cards](api#filling-in-the-hidden-cards)).

## The track

`red-1` is the protocol of `examples/`: Red Deck, white stake, a 2,000-step cap, and episodes
that end on a win. Agents rank by win rate, with its Wilson 95% interval; agents that win as
often (as all do until they first win) rank by the mean number of blinds beaten, with its
standard error and 95% interval. An episode that ends because the engine refused an action
scores 0 and isn't a win, as in `run_episodes`. The house baselines are listed apart: `random`,
and `smart_agent`, which reads face-down cards.

Results belong to a season: the jackdaw releases that play the same game. Before a new release
takes over, the Arena replays the season's ended episodes with it. An episode that ends in exactly
the state it was recorded in (the same RNG, every card in the same place) is one its agent would
have played the same way under the new release, so it stays. A release that fixes a rule may
play a few episodes differently: as long as that's at most 2% of the episodes on any board, those
are voided and go back to their agents' budgets, to play again on fresh seeds, and the season
goes on. A release that reaches more, or that changes the observation or the actions, starts a
new season.

## Verify an episode

Once an episode has ended, its seed and tape are public. With jackdaw installed:

```bash
jackdaw-arena tape <episode-id> -o tape.json
jackdaw-arena verify tape.json
```

`verify` starts a game from the tape's deck, stake and seed, plays every action, and compares
the final `state_hash` with the one the server published. Any jackdaw release that reproduces
it verifies the episode. One that doesn't may have changed the rules since the release the
tape was recorded with (its `engine_version`), and `verify` then says to check with that one.
The same in Python:

```python
import json
from jackdaw.core import Game

tape = json.load(open("tape.json"))
game = Game.new(tape["back"], int(tape["stake"]), tape["seed"])
for action in tape["tape"]:
    game.step(action)
assert game.state_hash() == tape["final_state_hash"]
```

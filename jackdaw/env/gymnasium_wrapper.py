"""Gymnasium wrapper for BalatroEnvironment compatible with SB3's MaskablePPO.

Flattens the factored action space into a ``Discrete(MAX_ACTIONS)`` space by
enumerating all legal :class:`FactoredAction` instances each step.  Exposes an
``action_masks()`` method so ``sb3_contrib.MaskablePPO`` can mask illegal slots.

The reward is pluggable: pass ``reward_fn`` (see :mod:`jackdaw.env.rewards`).

With :class:`~jackdaw.env.game_interface.DirectAdapter` the whole step (the
engine, the observation, the mask, the action table and the built-in rewards)
runs in Rust (``jackdaw._core.GymEnv``).  Any other adapter (a
:class:`~jackdaw.bridge.live.LiveAdapter`) takes the generic path: a
:class:`BalatroEnvironment` step, then the action table and the reward in
Python.  The two paths play the same.

Example::

    from jackdaw.env import BalatroGymnasiumEnv, DirectAdapter, ShapedReward

    env = BalatroGymnasiumEnv(adapter_factory=DirectAdapter, reward_fn=ShapedReward())
    obs, info = env.reset()
    mask = env.action_masks()
"""

from __future__ import annotations

import json
import math
import operator
import secrets
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from itertools import combinations
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces

from jackdaw import _core
from jackdaw.core import Game, IllegalActionError, ViewTracker
from jackdaw.core.game import _from_json
from jackdaw.env.action_space import ACTION_VERSION, DEFAULT_MAX_FREE_MOVES, ActionType
from jackdaw.env.balatro_env import BalatroEnvironment
from jackdaw.env.balatro_spec import balatro_game_spec
from jackdaw.env.game_interface import DirectAdapter, GameAdapter, game_state_from_parts
from jackdaw.env.game_spec import FactoredAction, GameActionMask, GameObservation
from jackdaw.env.rewards import RewardFn, ShapedReward, Transition, sparse_reward
from jackdaw.env.rust_gym import (
    OBS_LEN,
    EpisodeStarts,
    RustActionTable,
    factored_from_parts,
    gym_obs,
    gym_obs_and_mask,
    rust_reward,
    sampler_seed,
)
from jackdaw.env.sampler import Xoshiro256, subsample

MAX_ACTIONS: int = 500
# _MASK_TABLE[n]: the action mask of an n-action table (its first n slots set).
_MASK_TABLE = np.tri(MAX_ACTIONS + 1, MAX_ACTIONS, -1, dtype=np.bool_)
CARD_COMBO_BUDGET: int = 200

# Pre-compute entity layout from spec
_SPEC = balatro_game_spec()
_ENTITY_INFO: list[tuple[str, int, int]] = [
    (et.name, et.max_count, et.feature_dim) for et in _SPEC.entity_types
]
# Action types that take no targets at all
_SIMPLE_TYPES: frozenset[int] = frozenset(
    i
    for i, at in enumerate(_SPEC.action_types)
    if not at.needs_entity_target and not at.needs_card_select
)
# Entity-only action types (entity target, no card select)
_ENTITY_ONLY_TYPES: frozenset[int] = frozenset(
    i
    for i, at in enumerate(_SPEC.action_types)
    if at.needs_entity_target and not at.needs_card_select
)
# Entity + optional card select — the area of the run each entity indexes.
# A targeting Tarot/Spectral takes card targets; anything else takes none.
_TARGETED_ENTITY_SOURCES: dict[int, str] = {
    ActionType.UseConsumable: "consumables",
    ActionType.PickPackCard: "pack_cards",
}
# Card-only action types (card select, no entity) — PlayHand, Discard
_CARD_ONLY_TYPES: frozenset[int] = frozenset(
    i
    for i, at in enumerate(_SPEC.action_types)
    if at.needs_card_select and not at.needs_entity_target
)


def _subsample(items: Sequence[Any], budget: int, rng: Xoshiro256) -> Sequence[Any]:
    """Return *items* if within budget, else a random subsample (order kept)."""
    return subsample(items, budget, rng)


def _selection_sizes(n_cards: int, min_select: Any, max_select: Any) -> tuple[int, int]:
    """``(first, stop)`` of the selection-size range, validated like ``range()``."""
    upper = min(n_cards, max_select)
    lower = min(min_select, upper)
    return operator.index(lower), operator.index(upper + 1)


def _card_combos(
    legal_cards: tuple[int, ...], first: int, stop: int, required: int | None = None
) -> list[tuple[int, ...]]:
    """Enumerate all card-index combinations with sizes in ``range(first, stop)``.

    With *required* (Cerulean Bell's forced card), only the combinations
    that include it.
    """
    result: list[tuple[int, ...]] = []
    for k in range(first, stop):
        result.extend(combinations(legal_cards, k))
    if required is not None:
        result = [combo for combo in result if required in combo]
    return result


# FactoredAction is frozen, so identical actions can be shared across steps
# instead of being rebuilt (hundreds per step for PlayHand/Discard).  Only
# modest selection spaces are cached, which bounds the cache's memory
# (at most _CARD_ACTIONS_CACHE entries of _CACHE_MAX_COMBOS actions).
_CACHE_MAX_COMBOS = 1024
_CARD_ACTIONS_CACHE = 128


@lru_cache(maxsize=_CARD_ACTIONS_CACHE)
def _cached_card_actions(
    action_type: int,
    entity_target: int | None,
    legal_cards: tuple[int, ...],
    first: int,
    stop: int,
    required: int | None,
) -> tuple[FactoredAction, ...]:
    return tuple(
        FactoredAction(action_type=action_type, entity_target=entity_target, card_target=combo)
        for combo in _card_combos(legal_cards, first, stop, required)
    )


def _card_actions(
    action_type: int,
    entity_target: int | None,
    legal_cards: tuple[int, ...],
    min_select: Any,
    max_select: Any,
    rng: Xoshiro256,
    required: int | None = None,
) -> Sequence[FactoredAction]:
    """Card-selecting actions for one action type/entity, subsampled to budget.

    *required* restricts them to the selections that include that card.
    """
    n = len(legal_cards)
    first, stop = _selection_sizes(n, min_select, max_select)
    if sum(math.comb(n, k) for k in range(max(first, 0), stop)) <= _CACHE_MAX_COMBOS:
        actions = _cached_card_actions(
            action_type, entity_target, legal_cards, first, stop, required
        )
        return _subsample(actions, CARD_COMBO_BUDGET, rng)
    # Large selection spaces: sample the combinations first, then build only
    # the sampled actions (same draw: the population size is identical).
    combos = _subsample(_card_combos(legal_cards, first, stop, required), CARD_COMBO_BUDGET, rng)
    return [
        FactoredAction(action_type=action_type, entity_target=entity_target, card_target=combo)
        for combo in combos
    ]


@lru_cache(maxsize=1024)
def _target_action(action_type: int, entity_target: int | None = None) -> FactoredAction:
    """The single :class:`FactoredAction` with no card selection."""
    return FactoredAction(action_type=action_type, entity_target=entity_target)


def _offers(mask: GameActionMask, info: dict[str, Any], fa: FactoredAction) -> bool:
    """Whether :meth:`BalatroGymnasiumEnv._enumerate_actions` lists ``fa`` before it subsamples:
    the generic path's :meth:`BalatroGymnasiumEnv.offers` (the Rust env's ``offers``)."""
    t = int(fa.action_type)
    type_mask = mask.type_mask
    if not 0 <= t < len(type_mask) or not type_mask[t]:
        return False
    entity, cards = fa.entity_target, fa.card_target

    def entity_ok() -> bool:
        em = mask.entity_masks.get(t)
        return em is not None and entity is not None and 0 <= entity < len(em) and bool(em[entity])

    def selection_ok(min_select: int, max_select: int, takes: Sequence[int] | None = None) -> bool:
        if cards is None:
            return False
        legal = np.nonzero(mask.card_mask)[0].tolist()
        if takes is not None:
            taken = set(takes)
            legal = [c for c in legal if c in taken]
        first, stop = _selection_sizes(len(legal), min_select, max_select)
        sel = [int(c) for c in cards]
        return (
            first <= len(sel) < stop
            and all(a < b for a, b in zip(sel, sel[1:], strict=False))
            and set(sel) <= set(legal)
            and (mask.forced_card is None or mask.forced_card in sel)
        )

    if t in _SIMPLE_TYPES:
        return entity is None and cards is None
    if t in _ENTITY_ONLY_TYPES:
        return cards is None and entity_ok()
    if t in _CARD_ONLY_TYPES:
        return entity is None and selection_ok(mask.min_card_select, mask.max_card_select)
    if t in _TARGETED_ENTITY_SOURCES:
        if not entity_ok():
            return False
        area, g = _TARGETED_ENTITY_SOURCES[t], info["game"]._g
        try:
            lo, hi, needs = g.consumable_target_info(area, entity)
        except ValueError:  # past the end of the area
            return False
        return selection_ok(lo, hi, g.target_cards(area, entity)) if needs else cards is None
    return False


def _factored(action: Any) -> FactoredAction:
    """``action`` as a :class:`FactoredAction`: one already, or ``(action_type, entity_target,
    card_target)``."""
    if isinstance(action, FactoredAction):
        return action
    t, entity, cards = action
    return FactoredAction(
        action_type=int(t),
        entity_target=None if entity is None else int(entity),
        card_target=None if cards is None else tuple(int(c) for c in cards),
    )


def _parts(fa: FactoredAction) -> tuple[int, int | None, list[int] | None]:
    cards = None if fa.card_target is None else [int(c) for c in fa.card_target]
    entity = None if fa.entity_target is None else int(fa.entity_target)
    return int(fa.action_type), entity, cards


class BalatroGymnasiumEnv(gymnasium.Env):
    """Gymnasium wrapper exposing a flat Discrete action space with action masking.

    Parameters
    ----------
    adapter_factory:
        Callable that creates a fresh :class:`GameAdapter`.
    back_keys, stakes, max_steps, seed_prefix, end_on_win:
        Forwarded to :class:`BalatroEnvironment`.  ``end_on_win`` (default
        True) ends the episode when the run is won; pass False to play on
        into endless mode.
    reward_fn:
        ``reward_fn(transition) -> float``, called once per step with a
        :class:`~jackdaw.env.rewards.Transition`.  If it has a ``reset()``
        method, that is called on every :meth:`reset`.  See
        :mod:`jackdaw.env.rewards` for the built-in examples and how to
        write your own.
    reward_shaping:
        Shorthand when ``reward_fn`` is not given: True selects
        :class:`~jackdaw.env.rewards.ShapedReward`, False (default)
        :func:`~jackdaw.env.rewards.sparse_reward`.
    max_free_moves:
        After this many free moves in a row (joker and hand swaps, hand sorts) the
        table holds none until another action, but the swap that carries the last
        drag on: a drag counts once, however many swaps it takes.  ``None``: no cap.
    on_refusal:
        ``"truncate"`` (default) ends the episode on a table action the engine
        refuses, with the reason in ``info["balatro/refused"]``; ``"raise"`` raises
        its ``IllegalActionError``.  (A refusal means the masks and the engine
        disagree: an env bug.)
    copy:
        True (default): every :meth:`reset` and :meth:`step` returns fresh arrays.
        False: the observation's arrays and ``info["action_mask"]`` are views of
        buffers the env owns, which the next ``reset`` or ``step`` overwrites in
        place (the same values, without allocating them each step).  Copy what you
        keep across steps (a rollout buffer that stores the arrays themselves, a
        previous observation); :meth:`action_masks` still returns a fresh array.
        Not under a wrapper that keeps an episode's last observation across the
        ``reset`` after it: SB3's ``DummyVecEnv`` (``terminal_observation``) and
        gymnasium's ``SyncVectorEnv`` in ``SAME_STEP`` mode (``final_obs``).

    With :class:`~jackdaw.env.game_interface.DirectAdapter` a step the engine can't
    take yet ends the episode as truncated, with the reason in
    ``info["balatro/not_ported"]``.  :attr:`game` is a copy of the current run.
    :attr:`action_version` (also in :attr:`metadata`) is the action space's
    :data:`~jackdaw.env.action_space.ACTION_VERSION`: save it with a trained policy.
    """

    metadata: dict[str, Any] = {"render_modes": [], "action_version": ACTION_VERSION}
    action_version: int = ACTION_VERSION

    def __init__(
        self,
        adapter_factory: Callable[[], GameAdapter],
        back_keys: list[str] | None = None,
        stakes: list[int] | None = None,
        max_steps: int = 10_000,
        seed_prefix: str = "TRAIN",
        reward_shaping: bool = False,
        reward_fn: RewardFn | None = None,
        end_on_win: bool = True,
        max_free_moves: int | None = DEFAULT_MAX_FREE_MOVES,
        on_refusal: str = "truncate",
        copy: bool = True,
    ) -> None:
        super().__init__()
        if reward_fn is not None and reward_shaping:
            raise ValueError("Pass either reward_fn or reward_shaping=True, not both")
        if on_refusal not in ("truncate", "raise"):
            raise ValueError(f"on_refusal must be 'truncate' or 'raise', not {on_refusal!r}")
        if max_free_moves is not None and max_free_moves < 0:
            raise ValueError("max_free_moves must be None or at least 0")
        self.max_free_moves = max_free_moves
        self.on_refusal = on_refusal
        self.copy = copy
        if reward_fn is None:
            reward_fn = ShapedReward() if reward_shaping else sparse_reward
        self.reward_fn: RewardFn = reward_fn

        # A DirectAdapter run takes the whole step in jackdaw._core.GymEnv; other
        # adapters go through BalatroEnvironment.
        self._core: Any = None
        self._inner: BalatroEnvironment | None = None
        if isinstance(adapter_factory(), DirectAdapter):
            builtin = rust_reward(reward_fn)
            # A custom reward (or an override of _compute_reward) is computed in Python.
            self._python_reward = (
                builtin is None
                or type(self)._compute_reward is not BalatroGymnasiumEnv._compute_reward
            )
            kind, weights = ("none", None) if self._python_reward else builtin  # type: ignore[misc]
            self._starts = EpisodeStarts(back_keys, stakes, seed_prefix)
            back, stake, run_seed = self._starts.back_keys[0], self._starts.stakes[0], "INIT"
            self._core = _core.GymEnv(
                back, stake, run_seed, None, secrets.randbits(64), max_steps, end_on_win,
                kind, weights, max_free_moves,
            )  # fmt: skip
        else:
            self._inner = BalatroEnvironment(
                adapter_factory=adapter_factory,
                back_keys=back_keys,
                stakes=stakes,
                max_steps=max_steps,
                seed_prefix=seed_prefix,
                end_on_win=end_on_win,
                max_free_moves=max_free_moves,
                on_refusal=on_refusal,
            )

        # Observation space
        obs_spaces: dict[str, spaces.Space] = {
            "global": spaces.Box(
                -np.inf, np.inf, shape=(_SPEC.global_feature_dim,), dtype=np.float32
            ),
        }
        max_counts: list[int] = []
        for name, max_count, feat_dim in _ENTITY_INFO:
            obs_spaces[name] = spaces.Box(
                -np.inf, np.inf, shape=(max_count, feat_dim), dtype=np.float32
            )
            max_counts.append(max_count)
        obs_spaces["entity_counts"] = spaces.Box(
            low=0,
            high=np.array(max_counts, dtype=np.float32),
            shape=(len(_ENTITY_INFO),),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(obs_spaces)

        # Action space
        self.action_space = spaces.Discrete(MAX_ACTIONS)

        # Internal state.  The table's subsampling draws from a seeded xoshiro256**
        # (jackdaw.env.sampler), the generator the Rust table uses too.
        self._action_table: Sequence[FactoredAction] = []
        # The Rust table's length, as the last reset or step gave it.
        self._n_actions = 0
        if self._core is not None:
            self._action_table = RustActionTable(self._core)
            self._n_actions = self._core.n_actions
        self._rng = Xoshiro256(secrets.randbits(64))
        # The generic path's mask and info for the current state (offers, step_factored), the
        # key its player views name cards under, and whether its runs record their scoring.
        self._game_mask: GameActionMask | None = None
        self._game_info: dict[str, Any] = {}
        self._view_key = _core._player_view_key(self._rng.state)
        self._record_scoring = False
        # view_game(): the tracker it keeps once used, and its game for the current state.
        self._view_tracker: ViewTracker | None = None
        self._view_game: Game | None = None
        self._episode_max_ante: int = 1
        self._episode_blinds_beaten: int = 0
        # With copy=False: the buffers every reset and step writes, and the views handed out.
        self._obs_buffer = np.zeros(OBS_LEN, dtype=np.float32)
        self._mask_buffer = np.zeros(MAX_ACTIONS, dtype=np.bool_)
        self._mask_bytes = self._mask_buffer.view(np.uint8)
        self._obs_views = gym_obs(self._obs_buffer)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if self._view_tracker is not None:
            self._view_tracker.reset()
            self._view_game = None
        if self._core is not None:
            return self._rust_reset(seed)
        if seed is not None:
            self._rng = Xoshiro256(seed)
        self._view_key = _core._player_view_key(self._rng.state)

        kwargs: dict[str, Any] = {}
        if seed is not None:
            kwargs["seed"] = str(seed)

        assert self._inner is not None
        game_obs, game_mask, info = self._inner.reset(**kwargs)
        if self._record_scoring:
            self._run().record_scoring = True
        self._game_mask, self._game_info = game_mask, info
        self._episode_max_ante = self._inner.episode_ante
        self._episode_blinds_beaten = 0
        reward_reset = getattr(self.reward_fn, "reset", None)
        if callable(reward_reset):
            reward_reset()
        self._action_table = self._enumerate_actions(game_mask, info)
        obs = self._build_obs(game_obs)
        return self._output(obs), {"action_mask": self._output_mask()}

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._view_tracker is not None:
            table = self._action_table
            fa = table[int(action)] if 0 <= int(action) < len(table) else None
            return self._tracked_step(fa, int(action))
        if self._core is not None:
            return self._rust_step(int(action))
        return self._generic_step(self._action_table[action])

    def offers(self, action: Any) -> bool:
        """Whether the env offers ``action`` here: a :class:`FactoredAction` (or its
        ``(action_type, entity_target, card_target)``) that the action table holds, or would if
        it held every legal action instead of a sample. Its ``card_target`` lists hand indices in
        ascending order, as the table does. After the episode ends, nothing is offered."""
        fa = _factored(action)
        if self._core is not None:
            return bool(self._core.offers(*_parts(fa)))
        if self._game_mask is None or not self._action_table:
            return False
        return _offers(self._game_mask, self._game_info, fa)

    def step_factored(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """:meth:`step` with a factored action instead of an index: any action the env
        :meth:`offers`, whether or not the table's sample holds it. When the table holds no more
        than ``MAX_ACTIONS`` actions and keeps every card selection (a hand of at most 7 cards,
        no more than 200 selections of a kind), it holds every action the env offers; past
        that, it holds a sample, and this reaches the rest. The step is the one an index naming
        the action takes, and the next table is drawn as after it, so the same seed and the same
        actions replay the same episode however each action was given.

        Raises :class:`~jackdaw.core.IllegalActionError` for an action the env doesn't offer
        (nothing changes)."""
        fa = _factored(action)
        if self._view_tracker is not None:
            return self._tracked_step(fa, None)
        if self._core is not None:
            return self._rust_step(fa)
        if not self.offers(fa):
            raise IllegalActionError(f"{fa} is not an action the env offers here")
        return self._generic_step(fa)

    def player_view(self) -> dict[str, Any]:
        """What a player sees of the run now, as structured data (``jackdaw.player_view/1``,
        ``docs/api.md``): the hand, jokers, consumables, shop and pack with every card a player
        can see, face-down cards with their place and nothing else, the deck as the deck view
        shows it (a multiset), the blinds, hand levels, money and the rest, and with
        :attr:`record_scoring` on the last hand's scoring events. No RNG state, nothing to
        come. Cards are named by ids that stay the same while a player can follow the card,
        keyed from the episode's sampler seed so that they say nothing of the card itself."""
        if self._core is not None:
            return _from_json(json.loads(self._core.player_view()))
        return self._run().player_view(self._view_key)

    def view_game(self, fill: Mapping[int, Mapping[str, Any]] | None = None) -> Game:
        """The run as :meth:`player_view` shows it: a :class:`~jackdaw.core.Game` built from the
        view, its hidden parts stand-ins (:meth:`Game.from_player_view
        <jackdaw.core.Game.from_player_view>`), and kept across the episode with the env's own
        steps (:class:`~jackdaw.core.ViewTracker`), so it knows what the actions taught and no
        view lists. Jackdaw Arena's ``ArenaEnv.view_game()`` builds the same game from the same
        view: an agent that plans on it runs the same code locally and on the Arena (the run
        itself, hidden cards and all, is :attr:`game`). A copy: step it as you like.

        ``fill`` sets the face-down cards it names, by their ids in the view, to the deck view
        entries it gives (``Game.from_player_view``): the game is built again with them, and the
        games of the next states keep them. :attr:`Game.hidden_cards` lists what each can be.

        Once called, every later step of the env also rebuilds the game (about 0.2 ms)."""
        if self._view_tracker is None:
            self._view_tracker = ViewTracker()
        if self._view_game is None or fill is not None:
            self._view_game = self._view_tracker.update(self.player_view(), fill=fill)
        return self._view_game.clone()

    def _tracked_step(
        self, fa: FactoredAction | None, index: int | None
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """A step while :meth:`view_game` is in use: the tracker gets the state's game before
        it (if :meth:`view_game` didn't build it), and the action after (``fa``: the factored
        action, or the one at ``index`` in the table; ``None`` for an index past it)."""
        assert self._view_tracker is not None
        if self._view_game is None:
            self._view_game = self._view_tracker.update(self.player_view())
        if index is not None:
            if self._core is not None:
                out = self._rust_step(index)
            else:
                out = self._generic_step(self._action_table[index])
        elif self._core is not None:
            out = self._rust_step(fa)
        elif not self.offers(fa):
            raise IllegalActionError(f"{fa} is not an action the env offers here")
        else:
            out = self._generic_step(fa)
        if fa is not None:
            self._view_tracker.step(fa)
        self._view_game = None
        return out

    @property
    def record_scoring(self) -> bool:
        """Whether every run records how its hands score, so :meth:`player_view` shows the last
        hand's events (``last_play``). Off by default; recording never changes a run."""
        if self._core is not None:
            return bool(self._core.record_scoring)
        return self._record_scoring

    @record_scoring.setter
    def record_scoring(self, on: bool) -> None:
        if self._core is not None:
            self._core.record_scoring = bool(on)
            return
        self._record_scoring = bool(on)
        if self._inner is not None and self._game_mask is not None:
            self._run().record_scoring = bool(on)

    def _run(self) -> Game:
        """The generic path's run itself (the adapter's, not a copy)."""
        assert self._inner is not None
        return self._inner._adapter.game  # type: ignore[attr-defined]

    def _generic_step(
        self, factored: FactoredAction
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        assert self._inner is not None
        game_obs, terminated, truncated, game_mask, info = self._inner.step(factored)

        transition = Transition.from_step(factored, terminated, truncated, info)
        reward = self._compute_reward(transition)

        # Episode stats, tracked whatever the reward function
        self._episode_max_ante = max(self._episode_max_ante, transition.curr.ante)
        if transition.blind_beaten:
            self._episode_blinds_beaten += 1

        # Rebuild action table for next step
        if not (terminated or truncated):
            self._game_mask, self._game_info = game_mask, info
            self._action_table = self._enumerate_actions(game_mask, info)
        else:
            self._game_mask, self._game_info = None, {}
            self._action_table = []

        obs = self._output(self._build_obs(game_obs))
        step_info: dict[str, Any] = {"action_mask": self._output_mask()}
        if terminated or truncated:
            step_info["balatro/ante_reached"] = self._episode_max_ante
            step_info["balatro/rounds_beaten"] = self._episode_blinds_beaten
            step_info["balatro/won"] = self._inner.episode_won
            if "refused" in info:
                step_info["balatro/refused"] = info["refused"]
        return obs, reward, terminated, truncated, step_info

    def action_masks(self) -> np.ndarray:
        """Return bool mask of shape ``(MAX_ACTIONS,)`` for MaskablePPO."""
        n = self._n_actions if self._core is not None else len(self._action_table)
        return _MASK_TABLE[min(n, MAX_ACTIONS)].copy()

    @property
    def game(self) -> Game:
        """A copy of the current run."""
        if self._core is None:
            assert self._inner is not None
            return self._inner._adapter.game.clone()  # type: ignore[attr-defined]
        return Game(self._core.game())

    # ------------------------------------------------------------------
    # The Rust engine
    # ------------------------------------------------------------------

    def _rust_reset(self, seed: int | None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        back, stake, run_seed = self._starts.next(None if seed is None else str(seed))
        rng_seed = None if seed is None else sampler_seed(seed)
        if self.copy:
            data, self._n_actions = self._core.reset(
                back, stake, run_seed, None, rng_seed, mask=True
            )
        else:
            self._n_actions = self._core.reset_into(
                back, stake, run_seed, None, rng_seed, self._obs_buffer, self._mask_bytes
            )
        self._episode_max_ante = 1
        self._episode_blinds_beaten = 0
        reward_reset = getattr(self.reward_fn, "reset", None)
        if callable(reward_reset):
            reward_reset()
        if self.copy:
            obs, mask = gym_obs_and_mask(data)
            return obs, {"action_mask": mask}
        return self._obs_views, {"action_mask": self._mask_buffer}

    def _rust_step(
        self, action: int | FactoredAction
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        cut = self.on_refusal == "truncate"
        core = self._core
        if isinstance(action, int):
            step, step_into, args = core.step, core.step_into, (action,)
        else:
            step, step_into, args = core.step_factored, core.step_factored_into, _parts(action)
        if self.copy:
            data, reward, terminated, truncated, n, episode, not_ported, refused = step(
                *args, cut, mask=True
            )
            obs, mask = gym_obs_and_mask(data)
        else:
            reward, terminated, truncated, n, episode, not_ported, refused = step_into(
                *args, cut, self._obs_buffer, self._mask_bytes
            )
            obs, mask = self._obs_views, self._mask_buffer
        self._n_actions = n
        if self._python_reward:
            prev, curr, fa = self._core.last_transition()
            transition = Transition(
                prev=game_state_from_parts(prev),
                curr=game_state_from_parts(curr),
                action=factored_from_parts(fa),
                terminated=terminated,
                truncated=truncated,
                game=Game(self._core.game()),
            )
            reward = self._compute_reward(transition)
        info: dict[str, Any] = {"action_mask": mask}
        if terminated or truncated:
            ante, rounds, won = episode
            self._episode_max_ante = ante
            self._episode_blinds_beaten = rounds
            info["balatro/ante_reached"] = ante
            info["balatro/rounds_beaten"] = rounds
            info["balatro/won"] = won
            if not_ported is not None:
                info["balatro/not_ported"] = not_ported
            if refused is not None:
                info["balatro/refused"] = refused
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _compute_reward(self, transition: Transition) -> float:
        """Reward for one step.  Delegates to :attr:`reward_fn`; prefer
        passing a ``reward_fn`` over overriding this."""
        return float(self.reward_fn(transition))

    def _output(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The observation as handed out: *obs*, or (``copy=False``) the buffers' views
        holding its values."""
        if self.copy:
            return obs
        for key, value in obs.items():
            self._obs_views[key][...] = value
        return self._obs_views

    def _output_mask(self) -> np.ndarray:
        """The action mask as handed out: a fresh array, or (``copy=False``) the buffer."""
        if self.copy:
            return self.action_masks()
        self._mask_buffer[...] = self.action_masks()
        return self._mask_buffer

    def _build_obs(self, game_obs: GameObservation) -> dict[str, np.ndarray]:
        obs: dict[str, np.ndarray] = {
            "global": game_obs.global_context.astype(np.float32),
        }
        counts: list[int] = []
        for name, max_count, feat_dim in _ENTITY_INFO:
            arr = game_obs.entities.get(name)
            padded = np.zeros((max_count, feat_dim), dtype=np.float32)
            if arr is not None and arr.shape[0] > 0:
                n = min(arr.shape[0], max_count)
                padded[:n] = arr[:n]
                counts.append(n)
            else:
                counts.append(0)
            obs[name] = padded
        obs["entity_counts"] = np.array(counts, dtype=np.float32)
        return obs

    def _enumerate_actions(
        self, mask: GameActionMask, info: dict[str, Any]
    ) -> list[FactoredAction]:
        actions: list[FactoredAction] = []
        type_mask = mask.type_mask
        legal_cards: tuple[int, ...] | None = None

        for t in range(len(type_mask)):
            if not type_mask[t]:
                continue

            # --- Simple (no targets) ---
            if t in _SIMPLE_TYPES:
                actions.append(_target_action(t))

            # --- Entity-only ---
            elif t in _ENTITY_ONLY_TYPES:
                if t in mask.entity_masks:
                    for idx in np.nonzero(mask.entity_masks[t])[0].tolist():
                        actions.append(_target_action(t, idx))

            # --- Card-only (PlayHand / Discard) ---
            elif t in _CARD_ONLY_TYPES:
                if legal_cards is None:
                    legal_cards = tuple(np.nonzero(mask.card_mask)[0].tolist())
                min_select, max_select = mask.min_card_select, mask.max_card_select
                actions.extend(
                    _card_actions(
                        t, None, legal_cards, min_select, max_select, self._rng, mask.forced_card
                    )
                )

            # --- Entity + optional cards (UseConsumable / PickPackCard) ---
            elif t in _TARGETED_ENTITY_SOURCES:
                if t in mask.entity_masks:
                    legal_entities = np.nonzero(mask.entity_masks[t])[0].tolist()
                    area = _TARGETED_ENTITY_SOURCES[t]
                    game = info["game"]  # the run (LiveAdapter's shadow)
                    for e_idx in legal_entities:
                        try:
                            target_info = game._g.consumable_target_info(area, e_idx)
                        except ValueError:  # past the end of the area
                            continue
                        min_cards, max_cards, needs = target_info
                        if needs:
                            if legal_cards is None:
                                legal_cards = tuple(np.nonzero(mask.card_mask)[0].tolist())
                            # The legal cards it takes: Aura's have no edition (#69).
                            takes = set(game._g.target_cards(area, e_idx))
                            # A use highlights Cerulean Bell's card first, then the
                            # selection: without the card it is one card more than it
                            # names, and the same use as the selection that names it.
                            # Each use is listed once, with the card, as a play is (#49).
                            actions.extend(
                                _card_actions(
                                    t,
                                    e_idx,
                                    tuple(c for c in legal_cards if c in takes),
                                    min_cards,
                                    max_cards,
                                    self._rng,
                                    mask.forced_card,
                                )
                            )
                        else:
                            actions.append(_target_action(t, e_idx))

        # Subsample to budget if needed
        if len(actions) > MAX_ACTIONS:
            actions = _subsample(actions, MAX_ACTIONS, self._rng)

        return actions

"""A run in the Rust engine, with Python actions and snapshots."""

from __future__ import annotations

import enum
import json
import math
import random
from collections.abc import Mapping
from typing import Any

from jackdaw import _core
from jackdaw.core.views import (
    BlindView,
    CardView,
    CashOut,
    Discard,
    HandLevel,
    Play,
    Score,
    hand_levels,
)
from jackdaw.engine import actions as _actions
from jackdaw.engine.actions import GamePhase, decode_action, encode_action

IllegalActionError = _core.IllegalActionError
NotPortedError = _core.NotPortedError


class Legality(enum.StrEnum):
    """Which actions count as legal (``Game.legal_actions``).

    ``VANILLA`` is the game's own rules (Balatro 1.0.1o).  ``BALATROBOT`` keeps
    the vanilla actions that BalatroBot v1.5.2 also executes: the action's
    request passes the bot's argument, state and endpoint checks (run as a dry
    run in ``jackdaw-bot``).  See ``docs/balatrobot.md``.
    """

    VANILLA = "vanilla"
    BALATROBOT = "balatrobot"


def random_seed(rng: random.Random | None = None) -> str:
    """A new seed the way vanilla's ``random_string(8)`` makes one
    (misc_functions.lua:270-277): digits 1-9, and letters without ``O``."""
    r = rng or random.SystemRandom()
    out = []
    for _ in range(8):
        if r.random() > 0.7:
            out.append(chr(r.randint(ord("1"), ord("9"))))
        elif r.random() > 0.45:
            out.append(chr(r.randint(ord("A"), ord("N"))))
        else:
            out.append(chr(r.randint(ord("P"), ord("Z"))))
    return "".join(out)


def _to_json(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"$f": "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")}
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    return obj


def _from_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        if len(obj) == 1 and "$f" in obj:
            return float(obj["$f"])
        return {k: _from_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_from_json(v) for v in obj]
    return obj


class Game:
    """A Balatro run in the Rust engine.

    Create one with :meth:`new` or :meth:`from_dict`; advance it with
    :meth:`step`. Every step either completes or raises and leaves the game
    unchanged: :class:`IllegalActionError` for an action the rules refuse,
    :class:`NotPortedError` for game logic the Rust engine doesn't have yet.
    """

    __slots__ = ("_g",)

    def __init__(self, inner: _core.Game) -> None:
        self._g = inner

    @classmethod
    def new(
        cls,
        back: str = "b_red",
        stake: int = 1,
        seed: str | None = None,
        challenge: str | None = None,
    ) -> Game:
        """A new run at the blind-select screen. Without a seed, a random one."""
        return cls(_core.Game.new(back, stake, seed or random_seed(), challenge))

    @classmethod
    def from_dict(cls, snapshot: dict[str, Any]) -> Game:
        """The run a canonical snapshot describes."""
        return cls(_core.Game.from_snapshot(json.dumps(_to_json(snapshot))))

    @classmethod
    def from_player_view(
        cls,
        view: Mapping[str, Any],
        shadow: Game | None = None,
        *,
        seed: str | None = None,
        fill: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> Game:
        """A game built from a player view (:meth:`player_view`): every field the player sees
        is the view's, and the rest comes from ``shadow`` or is a stand-in. For an agent that
        plans with the engine where it has only the view (Jackdaw Arena), so that it plans on
        the same kind of state locally. ``docs/api.md`` has the details.

        - **The shadow** is a game built from an earlier view of the run, then stepped with the
          action taken since. It carries what the agent knows from its own actions though no
          view lists it: the consumables it used, the cards it played this ante, the hand sort
          it chose. Without one, the hidden counters are a new run's, with what the view's
          vouchers and jokers did to them. :class:`ViewTracker` keeps the shadow across a run.
        - **Stand-ins**: the RNG and the seed (the shadow's, or ``seed``'s), the draw pile's
          order (the view gives it as a multiset), face-down cards (taken from the cards the
          deck view counts as remaining, and left face down: read only what a player sees and
          they show no more than the view), a Stone Card's rank, play counts. A face-down card
          the player has seen (a Tarot turned it over) is the card the view shows.
        - **Sort ids** follow the view's card ids (:attr:`view_ids`): a card a player follows
          from one view to the next keeps its sort id.

        ``seed`` gives the game a new RNG and the draw pile a new order: rebuilds under several
        seeds are several guesses at what's hidden. The game's own :meth:`player_view` shows
        what ``view`` shows, card ids aside (and ``last_play``: it never played that hand).

        ``fill`` sets face-down cards instead: by each card's id in the view, the card it is,
        as a deck view entry (an entry of ``view["deck"]`` or of :attr:`hidden_cards`'
        ``fits``). Each must be a card the deck view counts as remaining, no more of one than it
        counts, and while the hand is in the order its last draw or sort left, keep it in order
        and leave every other face-down card one that fits; else ``ValueError``. The face-down
        cards it doesn't name get stand-ins around it."""
        try:
            text = json.dumps(view, allow_nan=False)
        except ValueError:  # a non-finite number, which JSON writes as {"$f": ...}
            text = json.dumps(_to_json(dict(view)))
        fill_text = (
            None if fill is None else json.dumps({str(int(k)): dict(v) for k, v in fill.items()})
        )
        return cls(
            _core.Game.from_player_view(
                text, None if shadow is None else shadow._g, seed, fill_text
            )
        )

    @property
    def view_ids(self) -> dict[int, int]:
        """For a game built from a player view, the sort id of each card the view named, by
        the card's id in the view (a copy and its steps keep them). Empty for other games."""
        return dict(self._g.view_ids)

    @property
    def hidden_cards(self) -> list[dict[str, Any]]:
        """For a game built from a player view, the face-down cards the view hid, as it was
        built: each one's ``id`` in the view, ``area`` (``"hand"``) and ``index``, ``fits``
        (what it can be as far as the view says: the cards the deck view counts as remaining
        that no card showing its face is, which, while the hand is in the order its last draw
        or sort left, fit its place; deck view entries, one per card) and ``card`` (what the
        game holds there: ``fill``'s card, or a stand-in). Empty for other games."""
        return json.loads(self._g.view_hidden)

    def to_dict(self) -> dict[str, Any]:
        """The canonical snapshot (``jackdaw.snapshot/1``)."""
        return _from_json(json.loads(self._g.snapshot()))

    def replace_state(self, snapshot: dict[str, Any]) -> None:
        """Replace the run's state with ``snapshot`` (an edited :meth:`to_dict`) at the same
        decision point. Unlike :meth:`from_dict`, the runtime no snapshot carries stays: the
        card-area settings BalatroBot's view reports (the deck's limit, a removed shop's
        areas), the hand's highlights (Cerulean Bell's forced card follows the snapshot), and
        the run's modes (:attr:`record_scoring`, :attr:`roll_bound`).
        The live lockstep reconciles its shadow run this way (``jackdaw.bridge.live``)."""
        self._g.replace_state(json.dumps(_to_json(snapshot)))

    def view(self, name: str) -> Any:
        """One section of :meth:`to_dict`, without exporting the rest: a top-level key
        (``"game"``, ``"hands"``, ``"current_round"``, ``"sets"``...), an area (``"hand"``,
        ``"jokers"``, ``"deck"``...) or ``"last_score"`` (under ``sim``). Each is what the
        snapshot holds there, except ``"tags"``: the tags' keys."""
        return _from_json(json.loads(self._g.view(name)))

    def replace_view(self, name: str, value: Any) -> None:
        """Write one section back (``value`` as :meth:`view` gives it) and keep the rest:
        :meth:`replace_state` of :meth:`to_dict` with that section replaced, with the same
        checks and the same runtime kept, without the snapshot's round trip, so it costs about
        what the section does. For what-if copies on a :meth:`clone`: the hand levels after a
        Planet, the jokers' counters after a discard, a hand to score with
        :meth:`preview_play`. Raises ``ValueError`` as :meth:`replace_state` does; the run is
        then unchanged."""
        self._g.replace_view(name, json.dumps(_to_json(value)))

    def replace_views(self, views: Mapping[str, Any]) -> None:
        """Write several sections back at once (``{name: value}``), as :meth:`replace_view`:
        for edits that only hold together, such as a card moved from ``"deck"`` to ``"hand"``
        (a card is in one area at a time). Two names that write the same part (an area and
        ``"areas"``, ``"last_score"`` and ``"sim"``) are refused."""
        self._g.replace_views({name: json.dumps(_to_json(value)) for name, value in views.items()})

    def scoring_cards(self, positions: Any) -> tuple[str, list[int]] | None:
        """What playing the hand cards at ``positions`` would score: ``(hand name, scoring
        positions)``, the scoring hand ``evaluate_play`` builds (the best hand's cards, every
        Stone Card, or every card with Splash). ``None`` for no cards."""
        out = self._g.scoring_cards([int(p) for p in positions])
        if out is None:
            return None
        name, scoring = out
        return name, list(scoring)

    def step(self, action: Any) -> None:
        """Take one action (a dataclass from :mod:`jackdaw.engine.actions`, or its
        tape form) and play until the game waits for the next decision."""
        self._g.step(json.dumps(encode_action(action)))

    def legal_actions(self, legality: Legality | str = Legality.VANILLA) -> list[Any]:
        """The legal actions (dataclasses from :mod:`jackdaw.engine.actions`), in a fixed
        order. ``PlayHand`` / ``Discard`` appear once each, with no cards, standing for any
        selection; a consumable that targets cards carries its default targets."""
        text = self._g.legal_actions(Legality(legality).value)
        return [decode_action(a) for a in json.loads(text)]

    def bot_view(self) -> dict[str, Any]:
        """BalatroBot's ``gamestate`` view of the run (``jackdaw-bot``), as the bot
        sends it: text fields carry names, false flags and empty areas are left out."""
        return json.loads(self._g.bot_view())

    def bot_request(self, action: Any) -> tuple[str, dict[str, Any]] | None:
        """The BalatroBot request that performs ``action`` here: ``(method, params)``, or
        ``None`` for a sim-only action (``RerollBoss``, ``BuyAndUse``). ``SortHand`` and the
        swaps become ``rearrange`` permutations."""
        out = self._g.bot_translate(json.dumps(encode_action(action)))
        if out is None:
            return None
        method, params = out
        return method, json.loads(params) or {}  # an empty Lua table encodes as []

    def apply_setup(self, op: dict[str, Any]) -> None:
        """Apply one parity setup operation (``tests/parity/harness.py``)."""
        self._g.apply_setup(json.dumps(op))

    def debug_add(
        self,
        key: str,
        *,
        seal: str | None = None,
        edition: str | None = None,
        enhancement: str | None = None,
        eternal: bool = False,
        perishable: int | None = None,
        rental: bool = False,
    ) -> int:
        """BalatroBot's ``add`` with the engine's names (``seal="Red"``,
        ``edition="foil"``, ``enhancement="m_steel"``, ``perishable`` in rounds): a
        joker, consumable, voucher, booster or playing card (``"H_A"``). Returns the
        card's sort id. Debug only (``docs/balatrobot.md``)."""
        return self._g.debug_add(key, seal, edition, enhancement, eternal, perishable, rental)

    def debug_set(self, **values: float) -> None:
        """BalatroBot's ``set``: ``money``, ``chips``, ``ante``, ``round``, ``hands``,
        ``discards``, written directly. Debug only."""
        for field, value in values.items():
            self._g.debug_set(field, float(value))

    def debug_restock_shop(self) -> None:
        """``set {shop: true}``: a new shop as on arrival (SHOP only). Debug only."""
        self._g.debug_restock_shop()

    @property
    def roll_bound(self) -> str | None:
        """The roll-bound mode for analysis: ``None`` in play, ``"low"`` or ``"high"``. Under a
        bound every chance roll (Lucky and Glass Cards, Space Joker, 8 Ball, Bloodstone and the
        other chance jokers, The Wheel, The Wheel of Fortune) and Misprint's roll takes its
        least (``"low"``) or most (``"high"``) lucky value and draws nothing from the RNG; card,
        pack and edition choices still draw. A :meth:`clone` carries the mode and
        :meth:`replace_state` keeps it; :meth:`to_dict` and :meth:`state_hash` leave it out, so
        :meth:`from_dict` starts without one. See :meth:`preview_play`."""
        return self._g.roll_bound

    @roll_bound.setter
    def roll_bound(self, bound: str | None) -> None:
        self._g.roll_bound = bound

    def debug_set_blind_disabled(self, disabled: bool = True) -> None:
        """Write the blind's ``disabled`` flag directly: none of ``Blind:disable``'s effects
        run. An analysis edit (as :meth:`replace_state` of a snapshot with
        ``blind.disabled`` changed). Debug only."""
        self._g.debug_set_blind_disabled(bool(disabled))

    def debug_clear_forced_selection(self) -> None:
        """Clear Cerulean Bell's forced selection on the hand cards and drop those cards from
        the highlights, as :meth:`replace_state` of a snapshot with the flags cleared does.
        Debug only."""
        self._g.debug_clear_forced_selection()

    def debug_set_hand(self, sort_ids: Any) -> None:
        """Make the hand the cards with these sort ids, in order, taken from the hand or the
        deck (SELECTING_HAND only). The deck keeps its other cards in order, followed by the
        hand cards not taken, so its length changes only when the new hand's size differs
        from the old. A card that enters the hand from the deck is face up, one that enters
        the deck face down. The same board as :meth:`replace_state` of the edited snapshot.
        Debug only."""
        self._g.debug_set_hand([int(i) for i in sort_ids])

    def clone(self) -> Game:
        """An independent copy of the run."""
        return Game(self._g.clone())

    def freeze(self) -> Game:
        """A copy that later steps of this run don't change (the env hands out its live run;
        freeze it to keep a state)."""
        return Game(self._g.clone())

    def state_hash(self) -> str:
        """The SHA-256 hex digest of the canonical snapshot (``tests/parity/canon.py``)."""
        return self._g.state_hash()

    def observation_buffer(self) -> tuple[bytearray, tuple[int, int, int, int, int]]:
        """The current state's observation (encoder v1) as raw data: native-endian float32
        values (global context, then hand, joker, consumable, shop and pack rows) and the row
        counts. :func:`jackdaw.env.rust_observation.encode_game` wraps it as an
        ``Observation``. It is the player's view: no card identity the player hasn't seen
        (``docs/rl-guide.md``, "Player view")."""
        return self._g.observation()

    @property
    def phase(self) -> GamePhase:
        return GamePhase(self._g.phase)

    @property
    def seed(self) -> str:
        return self._g.seed

    @property
    def ante(self) -> int:
        return int(self._g.ante)

    @property
    def round(self) -> int:
        return int(self._g.round)

    @property
    def dollars(self) -> int:
        return int(self._g.dollars)

    @property
    def chips(self) -> float:
        return self._g.chips

    @property
    def hands_left(self) -> int:
        return int(self._g.hands_left)

    @property
    def discards_left(self) -> int:
        return int(self._g.discards_left)

    @property
    def won(self) -> bool:
        return self._g.won

    # -- read-only views (jackdaw.core.views) -------------------------------------

    def _cards(self, area: str) -> tuple[CardView, ...]:
        return tuple(CardView.from_snapshot(c) for c in self.view(area))

    @property
    def hand(self) -> tuple[CardView, ...]:
        """The cards in hand, in hand order."""
        return self._cards("hand")

    @property
    def jokers(self) -> tuple[CardView, ...]:
        return self._cards("jokers")

    @property
    def consumables(self) -> tuple[CardView, ...]:
        return self._cards("consumables")

    @property
    def deck(self) -> tuple[CardView, ...]:
        """The draw pile; cards are drawn from the end."""
        return self._cards("deck")

    @property
    def discard_pile(self) -> tuple[CardView, ...]:
        return self._cards("discard")

    @property
    def shop_jokers(self) -> tuple[CardView, ...]:
        """The shop's cards for sale (jokers, consumables, playing cards)."""
        return self._cards("shop_jokers")

    @property
    def shop_vouchers(self) -> tuple[CardView, ...]:
        return self._cards("shop_vouchers")

    @property
    def shop_boosters(self) -> tuple[CardView, ...]:
        return self._cards("shop_booster")

    @property
    def pack_cards(self) -> tuple[CardView, ...]:
        """The open pack's cards to choose from."""
        return self._cards("pack_cards")

    @property
    def blind(self) -> BlindView | None:
        """The blind being played, or ``None`` before the first one."""
        d = self.view("blind")
        return BlindView.from_snapshot(d) if d else None

    @property
    def hand_levels(self) -> Mapping[str, HandLevel]:
        """Each poker hand's level and base score, by name (``"Flush"``...)."""
        return hand_levels(self.view("hands"))

    @property
    def tags(self) -> tuple[str, ...]:
        """The held tags' keys (``"tag_double"``...)."""
        return tuple(self.view("tags"))

    @property
    def last_score(self) -> Score | None:
        """What the last play scored, or ``None`` before any play."""
        d = self.view("last_score")
        return Score.from_snapshot(d) if d else None

    @property
    def record_scoring(self) -> bool:
        """Whether each play records how it scores (:attr:`last_play`), each discard what it
        does (:attr:`last_discard`) and each round what it pays (:attr:`last_cash_out`). Off
        by default; recording never changes the run."""
        return self._g.record_scoring

    @record_scoring.setter
    def record_scoring(self, on: bool) -> None:
        self._g.record_scoring = bool(on)

    @property
    def last_play(self) -> Play | None:
        """How the hand the last step played scored, event by event: each card's, edition's
        and joker's chips and mult, retriggers, the boss's changes, with the hand's chips and
        mult after each. Only while :attr:`record_scoring` is on; ``None`` after a step that
        played no hand."""
        text = self._g.last_play_json()
        return None if text is None else Play.from_json(_from_json(json.loads(text)))

    @property
    def last_discard(self) -> Discard | None:
        """What the last step's discard showed, event by event: its jokers' and seals'
        messages ("$3", "Upgrade!", "+1 Tarot"...) and the cards it destroyed rather than
        discarded. The player's discard, or The Hook's as a hand was played. Only while
        :attr:`record_scoring` is on; ``None`` after a step that discarded nothing."""
        text = self._g.last_discard_json()
        return None if text is None else Discard.from_json(_from_json(json.loads(text)))

    @property
    def last_cash_out(self) -> CashOut | None:
        """What the round the last step ended pays, row by row, as the cash-out screen lists
        it: the blind's reward, the hands and discards left, each joker's and tag's money, the
        interest, and their total (the Cash Out button's). Only while :attr:`record_scoring` is
        on; ``None`` after a step that ended no round."""
        text = self._g.last_cash_out_json()
        return None if text is None else CashOut.from_json(_from_json(json.loads(text)))

    def player_view(self, key: int) -> dict[str, Any]:
        """What a player sees of the run, as structured data (``jackdaw.player_view/1``,
        ``docs/api.md``), without what they can't: face-down cards keep their id and place and
        show nothing else, the deck is the multiset the deck view shows, and there is no seed,
        RNG state or anything still to come. With :attr:`record_scoring` on, ``last_play``
        holds the last hand's scoring events.

        Cards are named by ids derived from their identity in the run and ``key`` (taken modulo
        2**64): an id stays the same while a player can follow the card, and changes when they
        lose track of it (the card goes into the deck, or turns face down). Keep ``key`` from
        whoever reads the view, and the same for a whole run: the ids then say nothing of the
        cards. The environments keep one per episode (:meth:`BalatroGymnasiumEnv.player_view
        <jackdaw.env.BalatroGymnasiumEnv.player_view>`)."""
        return _from_json(json.loads(self._g.player_view(int(key) & 0xFFFF_FFFF_FFFF_FFFF)))

    def check(self, action: Any) -> str | None:
        """Why the rules refuse ``action`` here, or ``None`` when it is legal. The run is
        unchanged either way (the action is tried on a copy)."""
        trial = self._g.clone()
        try:
            trial.step(json.dumps(encode_action(action)))
        except IllegalActionError as exc:
            return str(exc)
        return None

    def preview_play(self, cards: Any, rolls: str | None = None) -> Score:
        """What playing these hand cards (indices) would score now: the real play on a copy,
        with hand evaluation, jokers, enhancements, editions, seals, the boss and the RNG. The
        run is unchanged. Raises :class:`IllegalActionError` for a selection the rules refuse.

        ``rolls="low"`` or ``"high"`` scores the play with every chance roll at its least or
        most lucky value (:attr:`roll_bound`): the lowest and highest score the play can give.
        ``None`` (the default) keeps the copy's own rolls, which are the ones the real play
        makes."""
        trial = Game(self._g.clone())
        if rolls is not None:
            trial.roll_bound = rolls
        trial.step(_actions.PlayHand(card_indices=tuple(cards)))
        score = trial.last_score
        assert score is not None, "a play records its score"
        return score

    def __repr__(self) -> str:
        return (
            f"Game(seed={self.seed!r}, ante={self.ante}, round={self.round}, "
            f"phase={self.phase.value!r}, dollars={self.dollars})"
        )

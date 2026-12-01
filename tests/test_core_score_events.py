"""The step traces (``Game.record_scoring``: ``last_play``, ``last_discard``, ``last_cash_out``).

Every ported joker's frozen scenarios replay with recording on: the states are the frozen ones,
so recording changes nothing; each play's events add up, one by one, to what it scored, each
discard's money to what it paid, and each round's cash-out rows to what Cash Out pays.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import pytest

from jackdaw.core import CashOut, Discard, Game, Play
from jackdaw.engine.actions import CashOut as CashOutAction
from jackdaw.engine.actions import Discard as DiscardAction
from jackdaw.engine.actions import PlayHand, SelectBlind
from tests.parity import frozen

_SCENARIOS = frozen.load("joker_scenarios.json")
# Events that set the chips and mult outright, rather than adding to them.
_SETS = {"level_up", "hand", "blind", "not_allowed", "plasma"}


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def _floor(x: float) -> float:
    return float(math.floor(x)) if math.isfinite(x) else x


def check_play(play: Play, selected: Sequence[int]) -> None:
    """The play's cards are the selected ones, and its events replay to its score."""
    assert sorted(play.played) == sorted(selected)
    assert set(play.scoring) <= set(play.played)
    assert [e.kind for e in play.events].count("hand") == 1
    pair: tuple[float, float] | None = None
    dollars = 0.0
    for ev in play.events:
        dollars += ev.dollars or 0.0
        if ev.kind == "level_up":
            assert pair is None, "a level-up after scoring started"
            continue
        if ev.kind in _SETS:
            pair = (ev.hand_chips, ev.hand_mult)
            continue
        assert pair is not None, f"{ev} before the hand's base"
        chips, mult = pair
        if ev.chips is not None:
            chips += ev.chips
        if ev.mult is not None:
            mult += ev.mult
        if ev.x_mult is not None:
            mult *= ev.x_mult
        if ev.swap:
            chips, mult = mult, chips
        assert _same(chips, ev.hand_chips) and _same(mult, ev.hand_mult), ev
        pair = (chips, mult)
    assert pair is not None
    assert _same(pair[0], play.score.chips) and _same(pair[1], play.score.mult)
    assert _same(_floor(pair[0] * pair[1]), play.score.total)
    assert dollars == pytest.approx(play.score.dollars)


def check_cash_out(cash: CashOut, game: Game) -> None:
    """The rows add up to what Cash Out pays, the blind's row first."""
    assert cash.rows and cash.rows[0].kind == "blind"
    assert sum(r.dollars for r in cash.rows) == pytest.approx(cash.total)
    assert game.player_view(0)["current_round"]["cash_out"] == cash.total


def check_discard(discard: Discard, game: Game, selected: Sequence[int], paid: float) -> None:
    """The discarded cards are the selected ones; the events' money is what the discard
    paid; destroyed cards are gone, and the rest are in the discard pile."""
    assert sorted(discard.cards) == sorted(selected) and not discard.hook
    assert sum(e.dollars or 0.0 for e in discard.events) == pytest.approx(paid)
    destroyed = {e.card for e in discard.events if e.kind == "destroyed"}
    pile = {c.sort_id for c in game.discard_pile}
    for card in discard.cards:
        assert (card in pile) != (card in destroyed), card


@pytest.mark.parametrize("key", sorted(_SCENARIOS))
def test_recorded_scenarios_reach_the_frozen_states(key: str) -> None:
    kinds: Counter[str] = Counter()
    for case in _SCENARIOS[key]:
        game = frozen.new_game(case["start"], case["setup"])
        game.record_scoring = True
        for action, digest in zip(case["tape"], case["digests"], strict=True):
            chosen = action[0] in ("PlayHand", "Discard")
            selected = [game.hand[i].sort_id for i in action[1]] if chosen else None
            phase, dollars = game.phase.value, game.dollars
            game.step(action)
            assert frozen.short(game.state_hash()) == digest, f"{key}: {action}"
            cash = game.last_cash_out
            ended = phase == "selecting_hand" and game.phase.value == "round_eval"
            assert (cash is not None) == ended, f"{key}: {action}"
            if cash is not None:
                check_cash_out(cash, game)
            discard = game.last_discard
            if action[0] == "Discard":
                assert discard is not None and selected is not None, f"{key}: {action}"
                check_discard(discard, game, selected, game.dollars - dollars)
            else:
                assert discard is None or discard.hook, f"{key}: a discard after {action}"
            play = game.last_play
            if action[0] != "PlayHand":
                assert play is None, f"{key}: a trace after {action}"
                continue
            assert play is not None and selected is not None, f"{key}: no trace after {action}"
            check_play(play, selected)
            kinds.update(e.kind for e in play.events)
    assert kinds["hand"] > 0


def test_a_glass_card_shatters_and_a_red_seal_retriggers() -> None:
    game = Game.new("b_red", 1, "TRACE1")
    game.record_scoring = True
    game.step(SelectBlind())
    glass = game.debug_add("H_A", enhancement="m_glass", seal="Red")
    joker = game.debug_add("j_joker", edition="holo")
    assert game.preview_play([0]).total > 0  # played on a copy: no trace here
    assert game.last_play is None
    position = next(i for i, c in enumerate(game.hand) if c.sort_id == glass)
    game.step(PlayHand((position,)))
    play = game.last_play
    assert play is not None and play.played == (glass,) and play.scoring == (glass,)
    kinds = [(e.kind, e.card) for e in play.events]
    assert kinds[0] == ("hand", None)
    assert ("retrigger", glass) in kinds  # the Red Seal
    assert kinds.count(("card", glass)) == 4  # chips and x2 mult, twice
    assert ("joker", joker) in kinds and ("edition", joker) in kinds
    check_play(play, [glass])
    game.record_scoring = False
    assert game.last_play is None


def test_trading_card_pays_and_destroys_the_card() -> None:
    game = Game.new("b_red", 1, "TRADE")
    game.record_scoring = True
    trading = game.debug_add("j_trading")
    game.step(SelectBlind())
    card = game.hand[0].sort_id
    game.step(DiscardAction((0,)))
    discard = game.last_discard
    assert discard is not None and discard.cards == (card,)
    pay, gone = discard.events
    assert (pay.kind, pay.card, pay.target, pay.dollars) == ("joker", trading, card, 3.0)
    assert (gone.kind, gone.card, gone.shattered) == ("destroyed", card, False)
    assert card not in {c.sort_id for c in game.discard_pile}
    game.step(PlayHand((0,)))
    assert game.last_discard is None


def test_the_cash_out_lists_each_row() -> None:
    # Red Stake: the Small Blind pays no reward, so its row pays nothing.
    game = Game.new("b_red", 2, "CASHOUT")
    game.record_scoring = True
    game.step(SelectBlind())
    assert game.blind is not None
    game.debug_set(chips=game.blind.chips, money=12)
    game.step(PlayHand((0,)))
    cash = game.last_cash_out
    assert cash is not None
    rows = [(r.kind, r.dollars, r.count) for r in cash.rows]
    assert rows == [("blind", 0.0, None), ("hands", 3.0, 3.0), ("interest", 2.0, 2.0)]
    blind, hands, interest = cash.rows
    assert (blind.blind, blind.saved) == ("bl_small", False)
    assert (hands.per, interest.per, interest.max) == (1.0, 1.0, 5.0)
    assert cash.total == 5.0
    game.step(CashOutAction())
    assert game.last_cash_out is None
    assert game.dollars == 12 + 5

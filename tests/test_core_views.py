"""The Game facade's read-only views, check() and preview_play() (jackdaw.core.views)."""

from __future__ import annotations

import json

import pytest

from jackdaw.core import CardView, Game, IllegalActionError
from jackdaw.engine.actions import BuyCard, PlayHand, SelectBlind


@pytest.fixture
def game() -> Game:
    g = Game.new("b_red", 1, "VIEWS001")
    g.step(SelectBlind())
    return g


def test_card_views_match_the_snapshot(game: Game) -> None:
    game.debug_add("j_joker", edition="foil")
    snap = game.to_dict()
    for area, cards in (("hand", game.hand), ("jokers", game.jokers), ("deck", game.deck)):
        assert [c.sort_id for c in cards] == [c["sort_id"] for c in snap["areas"][area]], area
    joker = game.jokers[0]
    assert isinstance(joker, CardView)
    assert (joker.key, joker.edition, joker.front) == ("j_joker", "foil", None)
    card = game.hand[0]
    assert card.front and card.suit and card.rank and card.key == "c_base"
    with pytest.raises(TypeError):
        card.ability["mult"] = 1  # read-only


def test_blind_levels_and_tags(game: Game) -> None:
    blind = game.blind
    assert blind is not None and blind.key == "bl_small" and blind.chips > 0
    levels = game.hand_levels
    assert levels["Pair"].level == 1 and levels["Pair"].visible
    assert not levels["Flush Five"].visible
    assert game.tags == ()
    assert game.last_score is None


def test_raw_views_are_the_snapshots_sections(game: Game) -> None:
    """`view(name)` reads one top-level section without exporting the rest (#83)."""
    snap = json.loads(game._g.snapshot())
    for key, section in snap.items():
        if key != "tags":  # the tags' keys, read by Game.tags
            assert json.loads(game._g.view(key)) == section, key
    assert json.loads(game._g.view("hand")) == snap["areas"]["hand"]
    with pytest.raises(ValueError, match="unknown view"):
        game._g.view("nope")


def test_facade_views_are_the_snapshots_sections(game: Game) -> None:
    snap = game.to_dict()
    assert game.view("hand") == snap["areas"]["hand"]
    assert game.view("game") == snap["game"]
    assert game.view("tags") == [t["key"] for t in snap["tags"]]


def _names(game: Game) -> list[str]:
    """Every name `view` takes: the snapshot's top-level keys, the areas and `last_score`."""
    snap = json.loads(game._g.snapshot())
    return [*snap, *snap["areas"], "last_score"]


def test_written_back_views_are_replace_state_of_the_edited_snapshot(game: Game) -> None:
    """`replace_view(name, json)` is `replace_state` of the snapshot with that section
    replaced, without the round trip (#88)."""
    game.debug_add("j_swashbuckler")
    game.debug_add("j_joker")
    before = game.state_hash()
    for name in _names(game):
        copy = game.clone()
        copy._g.replace_view(name, copy._g.view(name))
        assert copy.state_hash() == before, name
    # The Joker sells for more: Swashbuckler, which adds up the other jokers' sell values,
    # follows on both boards.
    snap = json.loads(game._g.snapshot())
    jokers = json.loads(game._g.view("jokers"))
    jokers[1]["costs"]["sell_cost"] += 5
    snap["areas"]["jokers"] = jokers
    written, reloaded = game.clone(), game.clone()
    written._g.replace_view("jokers", json.dumps(jokers))
    reloaded._g.replace_state(json.dumps(snap))
    assert written.state_hash() == reloaded.state_hash() != before
    assert written.jokers[0].ability["mult"] == game.jokers[0].ability["mult"] + 5
    # The hand levels after a Planet, through the facade.
    levels = game.view("hands")
    levels["Flush"]["level"] += 1
    game.replace_view("hands", levels)
    assert game.hand_levels["Flush"].level == 2


def test_written_back_views_move_a_card_between_areas(game: Game) -> None:
    hand, deck = game.view("hand"), game.view("deck")
    hand.append(deck.pop())
    before = game.state_hash()
    with pytest.raises(ValueError, match="two cards with sort id"):
        game.replace_view("hand", hand)  # the deck still holds the card
    assert game.state_hash() == before
    game.replace_views({"deck": deck, "hand": hand})
    assert [c.sort_id for c in game.hand] == [c["sort_id"] for c in hand]
    assert [c.sort_id for c in game.deck] == [c["sort_id"] for c in deck]


def test_a_refused_view_leaves_the_run(game: Game) -> None:
    before = game.state_hash()
    refused = {
        "bad JSON": lambda: game._g.replace_view("hands", "{"),
        "unknown view": lambda: game._g.replace_view("nope", "{}"),
        "expected an object": lambda: game._g.replace_view("hands", "[]"),
        "unknown center": lambda: game.replace_view(
            "hand", [{**game.view("hand")[0], "center": "c_nope"}, *game.view("hand")[1:]]
        ),
        "overlap": lambda: game.replace_views({"areas": game.view("areas"), "hand": []}),
        "the snapshot is at shop": lambda: game.replace_view("phase", "shop"),
    }
    for message, call in refused.items():
        with pytest.raises(ValueError, match=message):
            call()
        assert game.state_hash() == before, message


def test_written_back_views_keep_the_runs_modes(game: Game) -> None:
    """As `replace_state`: the modes stay and the recorded play is cleared."""
    game.record_scoring = True
    game.roll_bound = "high"
    game.step(PlayHand(card_indices=(0, 1)))
    assert game.last_play is not None
    game.replace_view("current_round", game.view("current_round"))
    assert game.record_scoring and game.roll_bound == "high"
    assert game.last_play is None


def test_written_back_views_carry_non_finite_numbers(game: Game) -> None:
    section = game.view("game")
    section["interest_cap"] = float("inf")
    game.replace_view("game", section)
    assert game.view("game")["interest_cap"] == float("inf")
    assert game.to_dict()["game"]["interest_cap"] == float("inf")


def test_check_leaves_the_run_alone(game: Game) -> None:
    before = game.state_hash()
    assert game.check(PlayHand(card_indices=(0,))) is None
    assert game.check(BuyCard(shop_index=0)) is not None  # no shop during a round
    assert game.state_hash() == before


def test_preview_play_is_the_real_play(game: Game) -> None:
    before = game.state_hash()
    preview = game.preview_play((0, 1))
    assert game.state_hash() == before
    game.step(PlayHand(card_indices=(0, 1)))
    assert game.last_score == preview
    with pytest.raises(IllegalActionError):
        game.clone().preview_play(())


def test_game_builder() -> None:
    from jackdaw.core import GameBuilder

    builder = (
        GameBuilder("b_red", stake=2, seed="DEMO0001")
        .boss("bl_hook")
        .select_blind()
        .joker("j_blueprint")
        .joker("j_joker", edition="polychrome")
        .card("H_A", enhancement="m_glass", seal="Red")
        .money(50)
    )
    game = builder.build()
    assert game.blind is not None and game.blind.key == "bl_hook"
    assert [j.key for j in game.jokers] == ["j_blueprint", "j_joker"]
    assert game.jokers[1].edition == "polychrome"
    ace = game.hand[-1]
    assert (ace.front, ace.key, ace.seal) == ("H_A", "m_glass", "Red")
    assert game.dollars == 50
    # build() hands out a copy: the builder's run goes on separately.
    builder.money(7)
    assert game.dollars == 50

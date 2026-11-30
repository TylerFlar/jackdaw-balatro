//! A game built from the player's view (`jackdaw_core::rebuild`): it shows what the view shows,
//! and lets the player do what the run lets them do.
//!
//! Random runs over backs, stakes, boards seeded with jokers and special cards, and bosses that
//! deal face down, shuffle the jokers or force a card: at every decision the run's view is built
//! into a game on the last one (stepped with the action since), and that game's own view must
//! be the run's, card ids aside, with the same legal actions.

use std::collections::HashMap;

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, EditionKind, Facing, Seal, center_by_key};
use jackdaw_core::debug::{AddKey, AddSpec};
use jackdaw_core::game::Game;
use jackdaw_core::rebuild::{
    self, Fill, Shadow, ViewIds, from_player_view, from_player_view_filled, same_view,
};
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use serde_json::{Value, json};

/// splitmix64: a small seeded generator, so the runs are the same every time.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, p: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }

    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }
}

const BACKS: [&str; 10] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_plasma",
    "b_checkered",
    "b_abandoned",
    "b_erratic",
    "b_zodiac",
];
const ENHANCEMENTS: [&str; 8] = [
    "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky",
];
/// Bosses that hide cards, shuffle the jokers, force a card, or keep their own count.
const BOSSES: [&str; 12] = [
    "bl_wheel",
    "bl_house",
    "bl_mark",
    "bl_fish",
    "bl_final_acorn",
    "bl_final_bell",
    "bl_pillar",
    "bl_water",
    "bl_needle",
    "bl_final_heart",
    "bl_psychic",
    "bl_eye",
];
/// Jokers whose card has its own size, plus some that shake or change the hidden counters.
const JOKERS: [&str; 12] = [
    "j_half",
    "j_photograph",
    "j_square",
    "j_wee",
    "j_dna",
    "j_trading",
    "j_drunkard",
    "j_troubadour",
    "j_satellite",
    "j_gros_michel",
    "j_joker",
    "j_burglar",
];

/// Consumables that change hand cards, face-down ones included: the ones that turn them over
/// (Tarots that convert, Death, Sigil, Ouija) and the ones that don't (Cryptid, Aura, a seal).
const CONSUMABLES: [&str; 9] = [
    "c_strength",
    "c_death",
    "c_star",
    "c_tower",
    "c_sigil",
    "c_ouija",
    "c_cryptid",
    "c_aura",
    "c_talisman",
];

/// A new run with a seeded board: jokers (some eternal), special cards and consumables, and
/// sometimes a boss on deck.
fn seeded_run(rng: &mut Rng, n: usize) -> Game {
    let spec = RunSpec {
        back: center_by_key(BACKS[n % BACKS.len()]).unwrap(),
        stake: 1 + (n % 8) as u8,
        seed: format!("REBUILD{n}"),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    if n.is_multiple_of(3) {
        return game;
    }
    for _ in 0..1 + rng.below(4) {
        let mut add = AddSpec::new(AddKey::Joker(center_by_key(rng.pick(&JOKERS)).unwrap()));
        if rng.chance(0.2) {
            add.edition = Some(*rng.pick(&[EditionKind::Foil, EditionKind::Negative]));
        }
        add.eternal = rng.chance(0.3);
        game.debug_add(&add).unwrap();
    }
    for _ in 0..rng.below(8) {
        let suit = rng.pick(&["H", "C", "D", "S"]);
        let rank = rng.pick(&["2", "5", "9", "T", "J", "Q", "K", "A"]);
        let mut add = AddSpec::new(AddKey::parse(&format!("{suit}_{rank}")).unwrap());
        if rng.chance(0.7) {
            add.enhancement = Some(center_by_key(rng.pick(&ENHANCEMENTS)).unwrap());
        }
        if rng.chance(0.3) {
            add.seal = Some(*rng.pick(&[Seal::Red, Seal::Blue, Seal::Gold, Seal::Purple]));
        }
        game.debug_add(&add).unwrap();
    }
    for _ in 0..rng.below(3) {
        let key = AddKey::parse(rng.pick(&CONSUMABLES)).unwrap();
        game.debug_add(&AddSpec::new(key)).unwrap();
    }
    if n % 3 == 1 {
        let boss = rng.pick(&BOSSES);
        game.apply_setup_op(&json!({"op": "force_boss", "key": boss}))
            .unwrap();
    }
    game
}

/// A random action, choosing cards for a play or a discard (the forced card included).
fn choose(rng: &mut Rng, game: &Game) -> Option<Action> {
    let legal = game.legal_actions();
    if legal.is_empty() {
        return None;
    }
    let has = |f: fn(&Action) -> bool| legal.iter().any(f);
    let action = if has(|a| matches!(a, Action::PlayHand(_))) && rng.chance(0.65) {
        Action::PlayHand(Vec::new())
    } else if has(|a| matches!(a, Action::Discard(_))) && rng.chance(0.5) {
        Action::Discard(Vec::new())
    } else if has(|a| matches!(a, Action::NextRound)) && rng.chance(0.5) {
        Action::NextRound
    } else {
        rng.pick(&legal).clone()
    };
    Some(match action {
        Action::PlayHand(_) => Action::PlayHand(selection(rng, game)),
        Action::Discard(_) => Action::Discard(selection(rng, game)),
        other => other,
    })
}

fn selection(rng: &mut Rng, game: &Game) -> Vec<usize> {
    let hand = game.gs.areas.hand();
    let mut picked: Vec<usize> = hand
        .iter()
        .position(|c| c.ability.forced_selection)
        .into_iter()
        .collect();
    let want = 1 + rng.below(hand.len().min(5));
    while picked.len() < want {
        let i = rng.below(hand.len());
        if !picked.contains(&i) {
            picked.push(i);
        }
    }
    picked.sort_unstable();
    picked
}

/// The last game built from a view, and the shadow: it, stepped with the action since, with the
/// playing cards that step destroyed (`jackdaw.core.ViewTracker` in Python).
#[derive(Default)]
struct Tracker {
    game: Option<Game>,
    ids: ViewIds,
    shadow: Option<Game>,
    gone: Vec<Card>,
}

impl Tracker {
    fn update(&mut self, view: &Value) -> Game {
        let base = self.shadow.as_ref().or(self.game.as_ref());
        let rebuilt = from_player_view(
            view,
            base.map(|game| Shadow {
                game,
                ids: &self.ids,
                gone: &self.gone,
            }),
            None,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        self.ids = rebuilt.ids;
        self.shadow = None;
        self.gone.clear();
        self.game.insert(rebuilt.game).clone()
    }

    fn step(&mut self, action: &Action) {
        let mut shadow = self.game.clone().expect("a game built");
        let before: Vec<Card> = shadow.playing_cards().copied().collect();
        if shadow.step(action).is_ok() {
            let alive: Vec<u32> = shadow.playing_cards().map(|c| c.sort_id).collect();
            self.gone = before
                .into_iter()
                .filter(|c| !alive.contains(&c.sort_id))
                .collect();
            self.shadow = Some(shadow);
        }
    }
}

const KEY: u64 = 0x5EED;

#[test]
fn every_view_of_a_run_builds_into_a_game_that_shows_it() {
    let mut rng = Rng(0x0BAD_5EED);
    let mut decisions = 0;
    let mut face_down = 0;
    let mut seen = 0;
    for n in 0..200 {
        let mut game = seeded_run(&mut rng, n);
        let mut tracker = Tracker::default();
        for step in 0..250 {
            if game.gs.phase == Phase::GameOver {
                break;
            }
            let at = format!("run {n} step {step} ({})", game.gs.phase.name());
            let view = game.player_view(KEY);
            face_down += view["hand"]
                .as_array()
                .unwrap()
                .iter()
                .chain(view["jokers"].as_array().unwrap())
                .filter(|c| c["face_down"] == json!(true))
                .count();
            seen += view["hand"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| c["face_down"] == json!(true) && !c["key"].is_null())
                .count();
            let rebuilt = tracker.update(&view);
            let again = rebuilt.player_view(KEY ^ 1);
            assert!(
                same_view(&again, &view),
                "{at}: the view differs\n{}\n{}",
                rebuild::without_ids(&again),
                rebuild::without_ids(&view)
            );
            assert_eq!(rebuilt.legal_actions(), game.legal_actions(), "{at}");
            assert_eq!(rebuilt.gs.phase, game.gs.phase, "{at}");
            // Every card the view names has the sort id the ids say.
            for (area, key) in [(AreaId::Hand, "hand"), (AreaId::Jokers, "jokers")] {
                for (c, vc) in rebuilt
                    .gs
                    .areas
                    .get(area)
                    .iter()
                    .zip(view[key].as_array().unwrap())
                {
                    assert_eq!(tracker.ids[&vc["id"].as_u64().unwrap()], c.sort_id, "{at}");
                }
            }
            decisions += 1;
            let Some(action) = choose(&mut rng, &game) else {
                break;
            };
            if game.step(&action).is_err() {
                break;
            }
            tracker.step(&action);
        }
    }
    assert!(decisions > 2_000, "{decisions} decisions");
    println!("{decisions} decisions, {face_down} face-down cards, {seen} of them seen");
    assert!(face_down > 100, "only {face_down} face-down cards");
    assert!(seen > 0, "no face-down card turned over and back");
}

/// Amber Acorn turns the jokers face down and shuffles them; each one the rebuild places where
/// the run's is has its size and sell button, and the ones that show neither differ only in
/// where they went.
#[test]
fn amber_acorn_s_jokers_keep_what_shows() {
    let spec = RunSpec {
        back: center_by_key("b_red").unwrap(),
        stake: 1,
        seed: "ACORN".to_owned(),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    for (key, eternal) in [
        ("j_wee", false),
        ("j_joker", true),
        ("j_half", false),
        ("j_greedy_joker", false),
    ] {
        let mut add = AddSpec::new(AddKey::Joker(center_by_key(key).unwrap()));
        add.eternal = eternal;
        game.debug_add(&add).unwrap();
    }
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_final_acorn"}))
        .unwrap();
    let mut tracker = Tracker::default();
    tracker.update(&game.player_view(KEY));
    game.step(&Action::SelectBlind).unwrap();
    tracker.step(&Action::SelectBlind);
    let view = game.player_view(KEY);
    let rebuilt = tracker.update(&view);
    assert!(same_view(&rebuilt.player_view(1), &view));
    let real = game.gs.areas.jokers();
    let built = rebuilt.gs.areas.jokers();
    assert!(
        built
            .iter()
            .all(|c| c.facing == jackdaw_core::card::Facing::Back)
    );
    for (r, b) in real.iter().zip(built.iter()) {
        assert_eq!(
            jackdaw_core::player_view::shape(r),
            jackdaw_core::player_view::shape(b)
        );
        assert_eq!(r.ability.eternal, b.ability.eternal);
    }
    let keys = |cs: jackdaw_core::area::Cards<'_>| {
        let mut k: Vec<_> = cs.iter().map(|c| c.center.key()).collect();
        k.sort_unstable();
        k
    };
    assert_eq!(
        keys(real),
        keys(built),
        "the same jokers, wherever they went"
    );
}

/// A seed gives other stand-ins: the same view, another draw pile order.
#[test]
fn a_seed_gives_other_stand_ins() {
    let spec = RunSpec {
        back: center_by_key("b_red").unwrap(),
        stake: 1,
        seed: "STANDINS".to_owned(),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    game.step(&Action::SelectBlind).unwrap();
    let view = game.player_view(KEY);
    let a = from_player_view(&view, None, Some("AAAA")).unwrap().game;
    let b = from_player_view(&view, None, Some("BBBB")).unwrap().game;
    assert!(same_view(&a.player_view(1), &view) && same_view(&b.player_view(2), &view));
    let order = |g: &Game| -> Vec<u32> {
        g.gs.areas
            .deck()
            .iter()
            .map(|c| c.base.unwrap().front.0.into())
            .collect()
    };
    assert_ne!(order(&a), order(&b));
    assert_eq!(a.gs.rng.seed_str(), "AAAA");
}

#[test]
fn a_view_that_doesnt_add_up_is_refused() {
    let spec = RunSpec {
        back: center_by_key("b_red").unwrap(),
        stake: 1,
        seed: "REFUSED".to_owned(),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    game.step(&Action::SelectBlind).unwrap();
    let view = game.player_view(KEY);
    let mut v = view.clone();
    v["format"] = json!("jackdaw.player_view/0");
    assert!(from_player_view(&v, None, None).is_err());
    let mut v = view.clone();
    v["deck_size"] = json!(43);
    let e = from_player_view(&v, None, None).unwrap_err();
    assert!(e.0.contains("remaining cards"), "{e}");
    // A shadow of another run.
    let other = Game::new_run(&RunSpec {
        back: center_by_key("b_blue").unwrap(),
        ..spec
    })
    .unwrap();
    let e = from_player_view(
        &view,
        Some(Shadow {
            game: &other,
            ids: &ViewIds::new(),
            gone: &[],
        }),
        None,
    )
    .unwrap_err();
    assert!(e.0.contains("another run"), "{e}");
}

// ---------------------------------------------------------------------------
// Face-down cards a player moved or saw, and Stone Cards' suits
// ---------------------------------------------------------------------------

/// A Red Deck run at its first hand.
fn dealt(seed: &str) -> Game {
    let mut game = Game::new_run(&RunSpec {
        back: center_by_key("b_red").unwrap(),
        stake: 1,
        seed: seed.to_owned(),
        challenge: None,
    })
    .unwrap();
    game.step(&Action::SelectBlind).unwrap();
    game
}

/// The hand cards at `at` as a boss deals them: face down and `wheel_flipped`.
fn deal_face_down(game: &mut Game, at: &[usize]) {
    let ids: Vec<u32> = game.gs.areas.hand().iter().map(|c| c.sort_id).collect();
    for &i in at {
        let c = game.gs.areas.card_mut(ids[i]).unwrap();
        c.facing = Facing::Back;
        c.wheel_flipped = true;
    }
}

fn add(game: &mut Game, key: &str) -> u32 {
    game.debug_add(&AddSpec::new(AddKey::parse(key).unwrap()))
        .unwrap()
}

/// What a game holds under each face-down card of `view`: its front, by the card's view id.
fn face_down_fronts(game: &Game, view: &Value) -> HashMap<u64, Option<u8>> {
    view["hand"]
        .as_array()
        .unwrap()
        .iter()
        .zip(game.gs.areas.hand().iter())
        .filter(|(vc, _)| vc["face_down"] == json!(true))
        .map(|(vc, c)| (vc["id"].as_u64().unwrap(), c.base.map(|b| b.front.0)))
        .collect()
}

/// The deck view's remaining cards, by key and front.
fn remaining(view: &Value) -> Vec<String> {
    let mut out: Vec<String> = view["deck"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|e| e["remaining"] == json!(true))
        .map(|e| format!("{}{}", e["key"], e["front"]))
        .collect();
    out.sort_unstable();
    out
}

/// Every draw sorts the hand, so the places of face-down cards show their ranges; once the
/// player moves one, they show nothing, and each card the shadow knows keeps its stand-in where
/// it went (#74): a swap of two face-down cards, a face-down card moved past a face-up one, and
/// the swaps back. A sort puts the stand-ins in order again.
#[test]
fn a_moved_face_down_card_keeps_its_stand_in() {
    let mut game = dealt("REPRO1");
    deal_face_down(&mut game, &[2, 3, 4]);
    let mut tracker = Tracker::default();
    let view = game.player_view(KEY);
    let mut held = face_down_fronts(&tracker.update(&view), &view);
    for swap in [
        Action::SwapHandRight(2),
        Action::SwapHandRight(2),
        Action::SwapHandRight(3),
        Action::SwapHandLeft(2),
        Action::SwapHandRight(1),
        Action::SwapHandLeft(4),
    ] {
        game.step(&swap).unwrap();
        tracker.step(&swap);
        let view = game.player_view(KEY);
        let rebuilt = tracker.update(&view);
        assert!(same_view(&rebuilt.player_view(KEY ^ 1), &view), "{swap:?}");
        let now = face_down_fronts(&rebuilt, &view);
        assert_eq!(now, held, "after {swap:?}, each card keeps its stand-in");
        held = now;
    }
    let sort = Action::SortHand(jackdaw_core::state::HandSort::Desc);
    game.step(&sort).unwrap();
    tracker.step(&sort);
    let rebuilt = tracker.update(&game.player_view(KEY));
    let keys: Vec<f64> = rebuilt
        .gs
        .areas
        .hand()
        .iter()
        .map(|c| c.get_nominal(false))
        .collect();
    assert!(keys.windows(2).all(|w| w[0] > w[1]), "{keys:?}");
}

/// A Tarot that changes cards turns each one over and back (card.lua:1108 and 1148): a
/// face-down card shows its face while it changes, keeps its place and its id, and its first
/// flip clears `wheel_flipped` (4119), so the deck view counts it as seen (#75). The game built
/// from the view has it as shown, face down.
#[test]
fn a_tarot_shows_the_face_down_card_it_changes() {
    for (tarot, targets) in [
        ("c_strength", vec![2]),
        ("c_empress", vec![2]),
        ("c_star", vec![2]),
        ("c_death", vec![2, 3]),
        ("c_death", vec![1, 2]),
    ] {
        let mut game = dealt("REPRO1");
        deal_face_down(&mut game, &[2, 5]);
        add(&mut game, tarot);
        let mut tracker = Tracker::default();
        let before = game.player_view(KEY);
        tracker.update(&before);
        let action = Action::UseConsumable {
            index: 0,
            targets: Some(targets.clone()),
        };
        game.step(&action).unwrap();
        tracker.step(&action);
        let view = game.player_view(KEY);
        let at = format!("{tarot} on {targets:?}");
        let real = game.gs.areas.hand()[2];
        assert!(real.facing == Facing::Back && !real.wheel_flipped, "{at}");
        let shown = &view["hand"][2];
        assert_eq!(shown["face_down"], json!(true), "{at}");
        assert_eq!(
            shown["id"], before["hand"][2]["id"],
            "{at}: the player follows it"
        );
        assert_eq!(shown["key"], json!(real.center.key()), "{at}");
        assert_eq!(
            shown["front"],
            json!(real.base.unwrap().front.get().key),
            "{at}"
        );
        // The other face-down card wasn't turned over: it shows nothing, and still counts.
        assert_eq!(view["hand"][5]["key"], Value::Null, "{at}");
        assert!(game.gs.areas.hand()[5].wheel_flipped, "{at}");
        assert_eq!(remaining(&view).len(), remaining(&before).len() - 1, "{at}");
        for rebuilt in [
            tracker.update(&view),
            from_player_view(&view, None, None).unwrap().game,
        ] {
            assert!(same_view(&rebuilt.player_view(KEY ^ 1), &view), "{at}");
            let built = rebuilt.gs.areas.hand()[2];
            assert_eq!(built.facing, Facing::Back, "{at}");
            assert_eq!(
                (built.center, built.base.map(|b| b.front)),
                (real.center, real.base.map(|b| b.front)),
                "{at}"
            );
            assert_eq!(rebuilt.legal_actions(), game.legal_actions(), "{at}");
        }
    }
}

/// Sigil and Ouija turn the whole hand over and back (card.lua:1229 and 1260): every face-down
/// card shows its new face, and the deck view counts none of them as remaining (#75).
#[test]
fn sigil_and_ouija_show_the_whole_hand() {
    for spectral in ["c_sigil", "c_ouija"] {
        let mut game = dealt("SIGIL");
        deal_face_down(&mut game, &[0, 3, 6]);
        add(&mut game, spectral);
        let mut tracker = Tracker::default();
        tracker.update(&game.player_view(KEY));
        let action = game
            .legal_actions()
            .into_iter()
            .find(|a| matches!(a, Action::UseConsumable { index: 0, .. }))
            .unwrap();
        game.step(&action).unwrap();
        tracker.step(&action);
        let view = game.player_view(KEY);
        for (vc, c) in view["hand"]
            .as_array()
            .unwrap()
            .iter()
            .zip(game.gs.areas.hand().iter())
        {
            assert_eq!(
                vc["face_down"],
                json!(c.facing == Facing::Back),
                "{spectral}"
            );
            assert_eq!(vc["front"], json!(c.base.unwrap().front.get().key));
        }
        assert!(
            game.gs
                .areas
                .hand()
                .iter()
                .any(|c| c.facing == Facing::Back)
        );
        assert_eq!(
            remaining(&view).len(),
            game.gs.areas.deck().len(),
            "{spectral}"
        );
        let rebuilt = tracker.update(&view);
        assert!(
            same_view(&rebuilt.player_view(KEY ^ 1), &view),
            "{spectral}"
        );
    }
}

/// Cryptid's copies of a card dealt face down join the hand face up, carrying its
/// `wheel_flipped` (`copy_card` copies the ability table, common_events.lua:2161-2167), so the
/// deck view counts them as remaining, as in the game; the card itself stays face down and
/// unseen. The game built from the view counts them so too.
#[test]
fn cryptid_s_copies_of_a_face_down_card_count_as_remaining() {
    let mut game = dealt("CRYPTID");
    deal_face_down(&mut game, &[3]);
    add(&mut game, "c_cryptid");
    let hidden = game.gs.areas.hand()[3];
    let before = game.player_view(KEY);
    let mut tracker = Tracker::default();
    tracker.update(&before);
    let action = Action::UseConsumable {
        index: 0,
        targets: Some(vec![3]),
    };
    game.step(&action).unwrap();
    tracker.step(&action);
    let view = game.player_view(KEY);
    let copies: Vec<&Card> = game
        .gs
        .areas
        .hand()
        .iter()
        .filter(|c| {
            c.sort_id != hidden.sort_id && c.base.map(|b| b.front) == hidden.base.map(|b| b.front)
        })
        .collect();
    assert_eq!(copies.len(), 2);
    assert!(
        copies
            .iter()
            .all(|c| c.facing == Facing::Front && c.wheel_flipped)
    );
    assert_eq!(remaining(&view).len(), remaining(&before).len() + 2);
    let pos = game
        .gs
        .areas
        .hand()
        .iter()
        .position(|c| c.sort_id == hidden.sort_id)
        .unwrap();
    assert_eq!(view["hand"][pos]["key"], Value::Null);
    let rebuilt = tracker.update(&view);
    assert!(same_view(&rebuilt.player_view(KEY ^ 1), &view));
}

/// The deck view puts every card in its suit's row, a Stone Card's too (UI_definitions.lua:
/// 3245-3247): a Stone shows its suit there, not its rank, and on its face neither (#76). The
/// game built from the view keeps each Stone's suit, and a Stone the shadow knows keeps its
/// suit and rank.
#[test]
fn a_stone_card_shows_its_suit_in_the_deck_view() {
    let mut game = Game::new_run(&RunSpec {
        back: center_by_key("b_red").unwrap(),
        stake: 1,
        seed: "STONES".to_owned(),
        challenge: None,
    })
    .unwrap();
    let stone = center_by_key("m_stone").unwrap();
    let add_stones = |game: &mut Game, keys: &[&str]| {
        for key in keys {
            let mut add = AddSpec::new(AddKey::parse(key).unwrap());
            add.enhancement = Some(stone);
            game.debug_add(&add).unwrap();
        }
    };
    // Into the deck, before the round.
    add_stones(&mut game, &["H_K", "S_2"]);
    let suits = |view: &Value| -> Vec<String> {
        let mut s: Vec<String> = view["deck"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|e| e["key"] == json!("m_stone"))
            .map(|e| {
                assert_eq!((&e["front"], &e["rank"]), (&Value::Null, &Value::Null));
                e["suit"].as_str().unwrap().to_owned()
            })
            .collect();
        s.sort_unstable();
        s
    };
    assert_eq!(suits(&game.player_view(KEY)), ["Hearts", "Spades"]);
    // Where each Stone is (hand, or elsewhere) and its suit.
    let real_suits = |g: &Game| -> Vec<(bool, &'static str)> {
        let mut s: Vec<(bool, &'static str)> = g
            .playing_cards()
            .filter(|c| c.is_stone())
            .map(|c| {
                let in_hand = g.gs.areas.hand().iter().any(|h| h.sort_id == c.sort_id);
                (in_hand, c.base.unwrap().suit.name())
            })
            .collect();
        s.sort_unstable();
        s
    };
    let mut tracker = Tracker::default();
    tracker.update(&game.player_view(KEY));
    game.step(&Action::SelectBlind).unwrap();
    tracker.step(&Action::SelectBlind);
    tracker.update(&game.player_view(KEY));
    // Into the hand, face up, during the round: the shadow doesn't know them.
    add_stones(&mut game, &["D_9", "C_A", "H_5"]);
    let view = game.player_view(KEY);
    assert_eq!(
        suits(&view),
        ["Clubs", "Diamonds", "Hearts", "Hearts", "Spades"]
    );
    let hand_stones: Vec<&Value> = view["hand"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["key"] == json!("m_stone"))
        .collect();
    assert!(hand_stones.len() >= 3);
    assert!(
        hand_stones
            .iter()
            .all(|c| c["suit"].is_null() && c["rank"].is_null())
    );
    let rebuilt = tracker.update(&view);
    assert!(same_view(&rebuilt.player_view(KEY ^ 1), &view));
    assert_eq!(real_suits(&rebuilt), real_suits(&game));
    // Each Stone in the hand keeps its suit and rank from one game to the next.
    let stones = |g: &Game, view: &Value| -> HashMap<u64, u8> {
        view["hand"]
            .as_array()
            .unwrap()
            .iter()
            .zip(g.gs.areas.hand().iter())
            .filter(|(_, c)| c.is_stone())
            .map(|(vc, c)| (vc["id"].as_u64().unwrap(), c.base.unwrap().front.0))
            .collect()
    };
    let held = stones(&rebuilt, &view);
    let sort = Action::SortHand(jackdaw_core::state::HandSort::SuitDesc);
    game.step(&sort).unwrap();
    tracker.step(&sort);
    let view = game.player_view(KEY);
    let again = tracker.update(&view);
    assert_eq!(stones(&again, &view), held);
    // Played, the Stones go to the discard pile, still by suit.
    let stone_at: Vec<usize> = game
        .gs
        .areas
        .hand()
        .iter()
        .enumerate()
        .filter(|(_, c)| c.is_stone())
        .map(|(i, _)| i)
        .take(5)
        .collect();
    let play = Action::PlayHand(stone_at);
    game.step(&play).unwrap();
    tracker.step(&play);
    let view = game.player_view(KEY);
    let rebuilt = tracker.update(&view);
    assert!(same_view(&rebuilt.player_view(KEY ^ 1), &view));
    assert_eq!(real_suits(&rebuilt), real_suits(&game));
}

// ---------------------------------------------------------------------------
// An agent's own fill of the hidden cards (#77)
// ---------------------------------------------------------------------------

/// `A♦ K♣ ?? ?? ?? 8♦ 7♥ 2♠`, sorted by rank: the three face-down cards are three of the 20
/// remaining cards between K♣ and 8♦, as `hidden` says. A fill sets the ones it names, and the
/// others get stand-ins that fit around them; the game shows the same view.
#[test]
fn a_fill_sets_the_face_down_cards_it_names() {
    let mut game = dealt("REPRO1");
    deal_face_down(&mut game, &[2, 3, 4]);
    let view = game.player_view(KEY);
    let plain = from_player_view(&view, None, None).unwrap();
    assert_eq!(plain.hidden.len(), 3);
    for (h, i) in plain.hidden.iter().zip(2..) {
        assert_eq!((h.area, h.index), (AreaId::Hand, i));
        assert_eq!(h.id, view["hand"][i]["id"].as_u64().unwrap());
        assert_eq!(h.fits().len(), 20);
        assert!(h.fits().contains(&h.card()), "a stand-in that fits");
    }
    let fits = plain.hidden[0].fits();
    let entry = |front: &str| {
        fits.iter()
            .find(|e| e["front"] == json!(front))
            .unwrap()
            .clone()
    };
    let fill: Fill = [
        (plain.hidden[0].id, entry("H_Q")),
        (plain.hidden[2].id, entry("S_9")),
    ]
    .into();
    let filled = from_player_view_filled(&view, None, None, &fill).unwrap();
    assert!(same_view(&filled.game.player_view(KEY ^ 1), &view));
    let fronts: Vec<&str> = filled
        .game
        .gs
        .areas
        .hand()
        .iter()
        .skip(2)
        .take(3)
        .map(|c| c.base.unwrap().front.get().key)
        .collect();
    assert_eq!((fronts[0], fronts[2]), ("H_Q", "S_9"));
    assert_eq!(filled.hidden[0].card(), entry("H_Q"));
    assert_eq!(
        filled.hidden[0].fits(),
        fits,
        "what fits is the view's, fill or not"
    );
    let keys: Vec<f64> = filled
        .game
        .gs
        .areas
        .hand()
        .iter()
        .map(|c| c.get_nominal(false))
        .collect();
    assert!(keys.windows(2).all(|w| w[0] > w[1]), "in order: {fronts:?}");
    assert_eq!(filled.game.legal_actions(), game.legal_actions());
}

/// A fill the view rules out is refused: a card that isn't hidden, one the deck view doesn't
/// count as remaining (or one more of it than it counts), one out of its place in a hand in
/// order, one that leaves another face-down card nothing that fits. Once the player moved a
/// card, the places show nothing, and any remaining card goes.
#[test]
fn a_fill_the_view_rules_out_is_refused() {
    let mut game = dealt("REPRO1");
    deal_face_down(&mut game, &[2, 3, 4]);
    let view = game.player_view(KEY);
    let hidden = from_player_view(&view, None, None).unwrap().hidden;
    let fits = hidden[0].fits();
    let entry = |front: &str| {
        let mut e = view["deck"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["front"] == json!(front))
            .unwrap()
            .clone();
        e.as_object_mut().unwrap().remove("remaining");
        e
    };
    let refused = |fill: Fill, why: &str| {
        let e = from_player_view_filled(&view, None, None, &fill).unwrap_err();
        assert!(e.0.contains(why), "{e}");
    };
    let face_up = view["hand"][0]["id"].as_u64().unwrap();
    refused([(face_up, fits[0].clone())].into(), "not a face-down card");
    refused(
        [(hidden[0].id, entry("D_A"))].into(),
        "not a card the deck view",
    );
    refused(
        [(hidden[0].id, entry("H_Q")), (hidden[1].id, entry("H_Q"))].into(),
        "not a card the deck view",
    );
    refused([(hidden[0].id, entry("C_4"))].into(), "out of its place");
    refused(
        [(hidden[0].id, entry("S_9")), (hidden[1].id, entry("H_Q"))].into(),
        "out of its place",
    );
    refused(
        [(hidden[2].id, entry("S_Q"))].into(),
        "no remaining card that fits",
    );
    // Moved, the places show nothing: a 4 goes anywhere.
    let swap = Action::SwapHandRight(2);
    let mut tracker = Tracker::default();
    tracker.update(&view);
    game.step(&swap).unwrap();
    tracker.step(&swap);
    let view = game.player_view(KEY);
    let shadow = tracker.shadow.as_ref().unwrap();
    let rebuilt = from_player_view_filled(
        &view,
        Some(Shadow {
            game: shadow,
            ids: &tracker.ids,
            gone: &[],
        }),
        None,
        &[(hidden[0].id, entry("C_4"))].into(),
    )
    .unwrap();
    assert!(same_view(&rebuilt.game.player_view(KEY ^ 1), &view));
    assert!(rebuilt.hidden.iter().all(|h| h.fits().len() > 20));
}

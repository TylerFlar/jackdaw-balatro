//! Writing sections of the snapshot back (`Game::replace_views`) gives the board
//! `Game::replace_state` of the edited snapshot gives, without the snapshot's round trip.
//!
//! Random runs over backs, stakes, and boards seeded with the jokers a frame of `Card:update`
//! keeps values for, jokers that shake, special cards, consumables and bosses that deal face
//! down or force a card. At every decision, each section written back as it is gives the run's
//! own board; and random edits of the sections (one section, or several that move a card
//! between areas) give what `replace_state` of the snapshot so edited gives: the same snapshot,
//! highlights and deck limit, the same cards in the areas written, the same legal actions and
//! the same play from there, or the same error with the run unchanged.

use std::collections::{BTreeMap, BTreeSet};

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, Seal, center_by_key};
use jackdaw_core::debug::{AddKey, AddSpec, SetField};
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_core::snapshot::view;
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

const BACKS: [&str; 6] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_abandoned",
    "b_erratic",
    "b_plasma",
];
/// The jokers `Card:update` keeps a value for (`update_cards`), jokers that shake, and some
/// that change what the run counts.
const JOKERS: [&str; 14] = [
    "j_swashbuckler",
    "j_throwback",
    "j_stencil",
    "j_steel_joker",
    "j_stone",
    "j_cloud_9",
    "j_drivers_license",
    "j_trading",
    "j_dna",
    "j_loyalty_card",
    "j_invisible",
    "j_juggler",
    "j_burglar",
    "j_joker",
];
const ENHANCEMENTS: [&str; 5] = ["m_steel", "m_stone", "m_glass", "m_lucky", "m_bonus"];
const CONSUMABLES: [&str; 4] = ["c_temperance", "c_strength", "c_death", "c_pluto"];
/// Bosses that deal face down, force a card, or debuff.
const BOSSES: [&str; 8] = [
    "bl_wheel",
    "bl_house",
    "bl_mark",
    "bl_fish",
    "bl_final_bell",
    "bl_pillar",
    "bl_psychic",
    "bl_hook",
];

/// A new run with a seeded board.
fn seeded_run(rng: &mut Rng, n: usize) -> Game {
    let spec = RunSpec {
        back: center_by_key(BACKS[n % BACKS.len()]).unwrap(),
        stake: 1 + (n % 8) as u8,
        seed: format!("REPLACE{n}"),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    game.set_record_scoring(n.is_multiple_of(2));
    if n % 4 == 3 {
        return game;
    }
    for _ in 0..1 + rng.below(4) {
        let mut add = AddSpec::new(AddKey::Joker(center_by_key(rng.pick(&JOKERS)).unwrap()));
        add.eternal = rng.chance(0.2);
        game.debug_add(&add).unwrap();
    }
    for _ in 0..rng.below(8) {
        let suit = rng.pick(&["H", "C", "D", "S"]);
        let rank = rng.pick(&["2", "9", "T", "K", "A"]);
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
    if !n.is_multiple_of(3) {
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
    let action = if has(|a| matches!(a, Action::PlayHand(_))) && rng.chance(0.6) {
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

/// Every name `view` takes: the snapshot's top-level keys, the areas and `last_score`.
fn names(game: &Game) -> Vec<String> {
    let mut names: Vec<String> = game
        .snapshot()
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    names.extend(AreaId::ALL.iter().map(|a| a.name().to_owned()));
    names.push("last_score".to_owned());
    names
}

fn area(name: &str) -> Option<AreaId> {
    AreaId::ALL.into_iter().find(|a| a.name() == name)
}

/// The snapshot with the section `name` set to `value`, given as `view` gives it.
fn put(snap: &mut Value, name: &str, value: Value) {
    if let Some(a) = area(name) {
        snap["areas"][a.name()] = value;
    } else if name == "last_score" {
        snap["sim"]["last_score"] = value;
    } else if name == "tags" {
        let keys = value.as_array().unwrap();
        snap["tags"] = keys.iter().map(|k| json!({"key": k})).collect();
    } else {
        snap[name] = value;
    }
}

/// The areas `views` writes.
fn written(views: &[(&str, Value)]) -> Vec<AreaId> {
    views
        .iter()
        .flat_map(|(name, _)| match *name {
            "areas" => AreaId::ALL.to_vec(),
            other => area(other).into_iter().collect(),
        })
        .collect()
}

/// A card without what a snapshot doesn't hold and `replace_views` keeps for the cards it
/// doesn't write, where `replace_state` starts it over.
fn kept(c: &Card) -> Card {
    let mut c = *c;
    c.wheel_flipped = false;
    c.view_epoch = 0;
    c.juice = false;
    c.ability.discarded = false;
    c
}

/// `a` (from `replace_views`) and `b` (from `replace_state`, whose snapshot is `b_snap`) are
/// the same board.
fn same_board(at: &str, a: &Game, b: &Game, b_snap: &Value, written: &[AreaId]) {
    assert_eq!(&a.snapshot(), b_snap, "{at}: the snapshot");
    assert_eq!(a.rt.highlighted, b.rt.highlighted, "{at}: the highlights");
    assert_eq!(a.rt.areas, b.rt.areas, "{at}: the card-area memo");
    assert_eq!(a.roll_bound(), b.roll_bound(), "{at}: the roll bound");
    assert_eq!(a.record_scoring(), b.record_scoring(), "{at}: recording");
    assert!(
        a.last_play().is_none() && b.last_play().is_none(),
        "{at}: the recorded play is cleared"
    );
    for area in AreaId::ALL {
        let (x, y) = (a.gs.areas.get(area), b.gs.areas.get(area));
        if written.contains(&area) {
            assert_eq!(x, y, "{at}: the cards of {area:?}");
        } else {
            let (x, y): (Vec<Card>, Vec<Card>) =
                (x.iter().map(kept).collect(), y.iter().map(kept).collect());
            assert_eq!(x, y, "{at}: the cards of {area:?}");
        }
    }
}

/// `a` and `b` play the same from here.
fn same_play(rng: &mut Rng, at: &str, mut a: Game, mut b: Game, steps: usize) {
    for i in 0..steps {
        assert_eq!(
            a.legal_actions(),
            b.legal_actions(),
            "{at}: step {i}'s legal actions"
        );
        let Some(action) = choose(rng, &a) else {
            break;
        };
        let (ra, rb) = (a.step(&action), b.step(&action));
        assert_eq!(ra, rb, "{at}: step {i}, {action:?}");
        if ra.is_err() {
            break;
        }
    }
    assert_eq!(a.snapshot(), b.snapshot(), "{at}: after {steps} steps");
}

fn add(v: &mut Value, x: f64) {
    if let Some(y) = v.as_f64() {
        *v = json!(y + x);
    }
}

type Views = Vec<(&'static str, Value)>;

/// Edits of the run's sections: what each does, and the views it writes back.
fn edits(rng: &mut Rng, g: &Game) -> Vec<(&'static str, Views)> {
    let v = |name: &str| view(&g.gs, name).unwrap();
    let cards = |name: &str| v(name).as_array().unwrap().clone();
    let mut out: Vec<(&'static str, Views)> = Vec::new();

    let mut hands = v("hands");
    let keys: Vec<String> = hands.as_object().unwrap().keys().cloned().collect();
    let k = rng.pick(&keys).clone();
    add(&mut hands[&k]["level"], 1.0);
    add(&mut hands[&k]["chips"], 10.0);
    add(&mut hands[&k]["mult"], 1.0);
    hands[&k]["visible"] = json!(true);
    out.push(("a hand levelled up", vec![("hands", hands)]));

    let mut game = v("game");
    add(&mut game["dollars"], 13.0);
    add(&mut game["skips"], 1.0);
    add(&mut game["joker_slots"], 1.0);
    out.push(("money, a skip, a joker slot", vec![("game", game)]));
    let mut game = v("game");
    game["hand_sort"] = json!("nope");
    out.push(("an unknown hand sort", vec![("game", game)]));

    let mut cr = v("current_round");
    add(&mut cr["hands_left"], 1.0);
    add(&mut cr["discards_left"], 1.0);
    out.push(("a hand and a discard more", vec![("current_round", cr)]));
    let mut rr = v("round_resets");
    add(&mut rr["ante"], 1.0);
    out.push(("an ante on", vec![("round_resets", rr)]));
    let mut sp = v("starting_params");
    add(&mut sp["hands"], 1.0);
    out.push(("a starting hand more", vec![("starting_params", sp)]));
    let mut rb = v("round_bonus");
    add(&mut rb["next_hands"], 1.0);
    out.push(("a bonus hand", vec![("round_bonus", rb)]));

    let jokers = cards("jokers");
    if !jokers.is_empty() {
        let mut j = jokers.clone();
        j.reverse();
        out.push(("the jokers reversed", vec![("jokers", Value::Array(j))]));
        let mut j = jokers.clone();
        add(&mut j[0]["costs"]["sell_cost"], 3.0);
        out.push(("a joker worth more", vec![("jokers", Value::Array(j))]));
        let mut j = jokers.clone();
        j.pop();
        out.push(("a joker gone", vec![("jokers", Value::Array(j))]));
        let mut j = jokers.clone();
        j[0]["center"] = json!("j_nope");
        out.push(("an unknown joker", vec![("jokers", Value::Array(j))]));
        // A copy with a new sort id, which the run then hands out after it.
        let mut j = jokers.clone();
        let mut sim = v("sim");
        let id = sim["next_sort_id"].as_u64().unwrap();
        let mut copy = jokers[0].clone();
        copy["sort_id"] = json!(id);
        j.push(copy);
        sim["next_sort_id"] = json!(id + 1);
        out.push((
            "a joker copied",
            vec![("jokers", Value::Array(j.clone())), ("sim", sim)],
        ));
        out.push((
            "a joker copied, sort id not handed out",
            vec![("jokers", Value::Array(j))],
        ));
    }

    let hand = cards("hand");
    let deck = cards("deck");
    if !hand.is_empty() {
        let i = rng.below(hand.len());
        let mut h = hand.clone();
        h[i]["facing"] = json!("back");
        out.push(("a hand card face down", vec![("hand", Value::Array(h))]));
        let mut h = hand.clone();
        h[i]["ability"]["forced_selection"] = json!(true);
        out.push(("a hand card forced", vec![("hand", Value::Array(h))]));
        let mut h = hand.clone();
        for c in &mut h {
            c["ability"]["forced_selection"] = Value::Null;
        }
        out.push(("no hand card forced", vec![("hand", Value::Array(h))]));
        let mut h = hand.clone();
        h[i]["ability"]["perma_debuff"] = json!(true);
        h[i]["debuff"] = json!(false);
        out.push((
            "a hand card debuffed for good",
            vec![("hand", Value::Array(h))],
        ));
        let mut h = hand.clone();
        h.reverse();
        out.push(("the hand reversed", vec![("hand", Value::Array(h))]));
        if !deck.is_empty() {
            let mut h = hand.clone();
            h[i]["sort_id"] = deck[0]["sort_id"].clone();
            out.push(("a deck card's sort id", vec![("hand", Value::Array(h))]));
            // A card drawn: the deck's last card into the hand.
            let (mut h, mut d) = (hand.clone(), deck.clone());
            h.push(d.pop().unwrap());
            out.push((
                "a card drawn",
                vec![("deck", Value::Array(d)), ("hand", Value::Array(h))],
            ));
            // A hand card back into the deck.
            let (mut h, mut d) = (hand.clone(), deck.clone());
            d.insert(0, h.remove(i));
            out.push((
                "a card put back",
                vec![("hand", Value::Array(h)), ("deck", Value::Array(d))],
            ));
        }
    }
    if deck.len() > 1 {
        let mut d = deck.clone();
        d.reverse();
        out.push(("the deck reversed", vec![("deck", Value::Array(d))]));
    }
    let discard = cards("discard");
    if !discard.is_empty() {
        let mut d = discard.clone();
        d.reverse();
        out.push((
            "the discard pile reversed",
            vec![("discard", Value::Array(d))],
        ));
    }
    let shop = cards("shop_jokers");
    if shop.len() > 1 {
        let mut s = shop.clone();
        s.swap(0, 1);
        out.push((
            "the shop's cards swapped",
            vec![("shop_jokers", Value::Array(s))],
        ));
    }
    let mut areas = v("areas");
    for (_, list) in areas.as_object_mut().unwrap() {
        list.as_array_mut().unwrap().reverse();
    }
    out.push(("every area reversed", vec![("areas", areas)]));

    let mut blind = v("blind");
    if !blind.is_null() {
        blind["disabled"] = json!(!blind["disabled"].as_bool().unwrap());
        out.push(("the blind switched", vec![("blind", blind)]));
    }
    let mut tags = v("tags");
    tags.as_array_mut().unwrap().push(json!("tag_double"));
    out.push(("a Double Tag", vec![("tags", tags)]));
    out.push(("an unknown tag", vec![("tags", json!(["tag_nope"]))]));
    let mut modifiers = v("modifiers");
    modifiers["flipped_cards"] = json!(4);
    out.push(("cards dealt face down", vec![("modifiers", modifiers)]));
    let mut sets = v("sets");
    sets["used_jokers"]
        .as_array_mut()
        .unwrap()
        .push(json!("j_joker"));
    out.push(("the Joker used", vec![("sets", sets)]));
    let mut usage = v("consumeable_usage");
    usage["by_key"]["c_pluto"] = json!(2);
    out.push(("Pluto used", vec![("consumeable_usage", usage)]));

    let mut rng_v = v("rng");
    if let Some((_, x)) = rng_v["streams"].as_object_mut().unwrap().iter_mut().next() {
        *x = json!(0.123_456_789);
    }
    out.push(("a stream moved", vec![("rng", rng_v)]));
    let (mut run, mut rng_v) = (v("run"), v("rng"));
    run["seed"] = json!("NEWSEED1");
    rng_v["seed"] = json!("NEWSEED1");
    out.push(("a new seed", vec![("run", run.clone()), ("rng", rng_v)]));
    out.push(("a new seed for the run alone", vec![("run", run)]));

    let mut sim = v("sim");
    add(&mut sim["next_sort_id"], 5.0);
    out.push(("sort ids skipped", vec![("sim", sim)]));
    let mut sim = v("sim");
    sim["next_sort_id"] = json!(0);
    out.push(("sort ids handed out again", vec![("sim", sim)]));
    let last_score = v("last_score");
    out.push(("no last score", vec![("last_score", Value::Null)]));
    if !last_score.is_null() {
        let mut l = last_score;
        add(&mut l["total"], 100.0);
        out.push(("a better last score", vec![("last_score", l)]));
    }
    let mut pack = v("pack");
    if !pack.is_null() {
        add(&mut pack["choices_remaining"], 1.0);
        out.push(("a pick more", vec![("pack", pack)]));
    }
    let other = if g.gs.phase == Phase::Shop {
        "blind_select"
    } else {
        "shop"
    };
    out.push(("another phase", vec![("phase", json!(other))]));
    out.push((
        "another schema",
        vec![("schema", json!("jackdaw.snapshot/2"))],
    ));
    out
}

#[test]
fn written_views_are_replace_state_of_the_edited_snapshot() {
    let mut rng = Rng(0x0BAD_C0DE);
    let (mut accepted, mut refused) = (0, 0);
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut phases: BTreeMap<&str, usize> = BTreeMap::new();
    for n in 0..10 {
        let mut game = seeded_run(&mut rng, n);
        let names = names(&game);
        for step in 0..80 {
            if game.gs.phase == Phase::GameOver {
                break;
            }
            *phases.entry(game.gs.phase.name()).or_default() += 1;
            let at = format!("run {n} step {step} ({})", game.gs.phase.name());
            // The board to write on, with highlights to keep or drop and, in some runs, a
            // roll bound to keep.
            let mut base = game.clone();
            if rng.chance(0.3) {
                base.rt.highlighted = game
                    .gs
                    .areas
                    .hand()
                    .iter()
                    .filter(|_| rng.chance(0.3))
                    .map(|c| c.sort_id)
                    .collect();
            }
            if n % 5 == 1 {
                base.set_roll_bound(Some(jackdaw_core::rng::RollBound::High));
            }
            let snap = base.snapshot();
            let mut reloaded = base.clone();
            reloaded.replace_state(&snap).unwrap();
            // Each section written back as it is (a few at each decision, in turn).
            for name in names.iter().skip(step % 10).step_by(10) {
                let mut b = base.clone();
                let v = view(&base.gs, name).unwrap();
                b.replace_views(&[(name.as_str(), &v)])
                    .unwrap_or_else(|e| panic!("{at}: {name}: {e}"));
                let written = written(&[(name.as_str(), v)]);
                let at = format!("{at}, {name} as it is");
                same_board(&at, &b, &reloaded, &snap, &written);
            }
            // Edits.
            let all = edits(&mut rng, &base);
            for _ in 0..2 {
                let (what, views) = &all[rng.below(all.len())];
                seen.insert(*what);
                let at = format!("{at}, {what}");
                let mut snap = snap.clone();
                for (name, v) in views {
                    put(&mut snap, name, v.clone());
                }
                let refs: Vec<(&str, &Value)> = views.iter().map(|(n, v)| (*n, v)).collect();
                let (mut a, mut b) = (base.clone(), base.clone());
                match (a.replace_views(&refs), b.replace_state(&snap)) {
                    (Ok(()), Ok(())) => {
                        accepted += 1;
                        same_board(&at, &a, &b, &b.snapshot(), &written(views));
                        same_play(&mut rng, &at, a, b, 2);
                    }
                    (Err(x), Err(y)) => {
                        refused += 1;
                        assert_eq!(x, y, "{at}: the error");
                        assert_eq!(a.snapshot(), base.snapshot(), "{at}: refused, unchanged");
                        assert_eq!(a.rt.highlighted, base.rt.highlighted, "{at}");
                    }
                    (x, y) => panic!("{at}: replace_views gave {x:?}, replace_state {y:?}"),
                }
            }
            // On into the run: some hands win the blind, some shops have money to spend.
            if game.gs.phase == Phase::SelectingHand && rng.chance(0.3) {
                game.debug_set(SetField::Chips(1e12));
            }
            if game.gs.phase == Phase::Shop && rng.chance(0.3) {
                game.debug_set(SetField::Money(200.0));
            }
            let Some(action) = choose(&mut rng, &game) else {
                break;
            };
            if game.step(&action).is_err() {
                break;
            }
        }
    }
    println!("decisions {phases:?}; edits {accepted} accepted, {refused} refused");
    for phase in Phase::ALL.into_iter().filter(|&p| p != Phase::GameOver) {
        let n = phases.get(phase.name()).copied().unwrap_or(0);
        assert!(n >= 10, "{n} decisions in {}", phase.name());
    }
    assert!(
        accepted > 600 && refused > 150,
        "{accepted} accepted, {refused} refused"
    );
    assert!(
        seen.len() > 35,
        "only {} kinds of edit: {seen:?}",
        seen.len()
    );
}

//! The step traces (`jackdaw_core::trace`): recording a run changes nothing in it, each play's
//! events account for its score, each discard's for the money it paid and the cards it
//! destroyed, and each round's cash-out rows for what the Cash Out button pays.
//!
//! Random runs over backs, stakes and boards seeded with jokers, editions, enhancements and
//! seals: a twin that doesn't record must reach the same state after every step, and every
//! recorded play must replay, event by event, to the chips, mult, total and money it scored.

use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{EditionKind, Seal, center_by_key};
use jackdaw_core::debug::{AddKey, AddSpec, SetField};
use jackdaw_core::game::{Game, StepError};
use jackdaw_core::lua;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use jackdaw_core::trace::{
    CashOutKind, CashOutTrace, DiscardKind, DiscardTrace, Note, PlayTrace, ScoreKind,
};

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

const BACKS: [&str; 8] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_plasma",
    "b_checkered",
    "b_abandoned",
];
const ENHANCEMENTS: [&str; 8] = [
    "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky",
];

fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

/// A new run with a seeded board: jokers (some with editions or stickers) and special cards on
/// top of the deck.
fn seeded_run(rng: &mut Rng, n: usize) -> Game {
    let spec = RunSpec {
        back: center_by_key(BACKS[n % BACKS.len()]).unwrap(),
        stake: 1 + (n % 8) as u8,
        seed: format!("TRACE{n}"),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    let jokers = jackdaw_core::joker::ported();
    for _ in 0..2 + rng.below(4) {
        let mut add = AddSpec::new(AddKey::Joker(center_by_key(rng.pick(&jokers)).unwrap()));
        if rng.chance(0.3) {
            add.edition = Some(*rng.pick(&[
                EditionKind::Foil,
                EditionKind::Holo,
                EditionKind::Polychrome,
                EditionKind::Negative,
            ]));
        }
        add.eternal = rng.chance(0.1);
        game.debug_add(&add).unwrap();
    }
    for _ in 0..rng.below(10) {
        let suit = rng.pick(&["H", "C", "D", "S"]);
        let rank = rng.pick(&["2", "5", "9", "T", "J", "Q", "K", "A"]);
        let key = format!("{suit}_{rank}");
        let mut add = AddSpec::new(AddKey::parse(&key).unwrap());
        if rng.chance(0.7) {
            add.enhancement = Some(center_by_key(rng.pick(&ENHANCEMENTS)).unwrap());
        }
        if rng.chance(0.4) {
            add.seal = Some(*rng.pick(&[Seal::Red, Seal::Blue, Seal::Gold, Seal::Purple]));
        }
        if rng.chance(0.2) {
            add.edition = Some(*rng.pick(&[
                EditionKind::Foil,
                EditionKind::Holo,
                EditionKind::Polychrome,
            ]));
        }
        game.debug_add(&add).unwrap();
    }
    game
}

/// A random action, choosing cards for a play or a discard (the forced card included).
fn choose(rng: &mut Rng, game: &Game) -> Option<Action> {
    let legal = game.legal_actions();
    if legal.is_empty() {
        return None;
    }
    let play = legal.iter().any(|a| matches!(a, Action::PlayHand(_)));
    let discard = legal.iter().any(|a| matches!(a, Action::Discard(_)));
    let next_round = legal.iter().any(|a| matches!(a, Action::NextRound));
    let action = if play && rng.chance(0.65) {
        Action::PlayHand(Vec::new())
    } else if discard && rng.chance(0.6) {
        Action::Discard(Vec::new())
    } else if next_round && rng.chance(0.5) {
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

/// The play's events account for what it scored.
fn check_play(game: &Game, play: &PlayTrace, selected: &[u32], at: &str) {
    let score = game
        .gs
        .sim
        .last_score
        .as_ref()
        .expect("a play records its score");
    assert_eq!(play.hand, score.hand_type, "{at}");
    let mut played = play.played.clone();
    played.sort_unstable();
    let mut chosen = selected.to_vec();
    chosen.sort_unstable();
    assert_eq!(played, chosen, "{at}: the played cards");
    assert!(
        play.scoring.iter().all(|id| play.played.contains(id)),
        "{at}"
    );

    let mut pair: Option<(f64, f64)> = None;
    let mut dollars = 0.0;
    let mut hands = 0;
    for (n, ev) in play.events.iter().enumerate() {
        let at = format!("{at} event {n} {:?}", ev.kind);
        dollars += ev.dollars.unwrap_or(0.0);
        if ev.kind == ScoreKind::LevelUp {
            assert!(pair.is_none(), "{at}: a level-up after scoring started");
            continue;
        }
        if ev.kind.sets_score() {
            hands += usize::from(ev.kind == ScoreKind::Hand);
            pair = Some((ev.hand_chips, ev.hand_mult));
            continue;
        }
        let (mut c, mut m) = pair.unwrap_or_else(|| panic!("{at}: before the hand's base"));
        if let Some(x) = ev.chips {
            c = lua::add(c, x);
        }
        if let Some(x) = ev.mult {
            m = lua::add(m, x);
        }
        if let Some(x) = ev.x_mult {
            m = lua::mul(m, x);
        }
        if ev.swap {
            (c, m) = (m, c);
        }
        assert!(
            same(c, ev.hand_chips) && same(m, ev.hand_mult),
            "{at}: {c} x {m} replayed, {} x {} recorded",
            ev.hand_chips,
            ev.hand_mult
        );
        pair = Some((c, m));
    }
    assert_eq!(hands, 1, "{at}: one hand event");
    let (c, m) = pair.unwrap();
    assert!(
        same(c, score.chips) && same(m, score.mult),
        "{at}: the final chips and mult"
    );
    assert!(
        same(lua::floor(lua::mul(c, m)), score.total),
        "{at}: the total"
    );
    assert!(
        (dollars - score.dollars).abs() < 1e-9,
        "{at}: {dollars} in events, {} paid",
        score.dollars
    );
}

/// The rows add up to the Cash Out button's money, in the screen's order.
fn check_cash_out(game: &Game, cash: &CashOutTrace, at: &str) {
    assert_eq!(
        game.gs.phase,
        Phase::RoundEval,
        "{at}: a cash out outside round_eval"
    );
    let sum: f64 = cash.rows.iter().map(|r| r.dollars).sum();
    assert!(
        (sum - cash.total).abs() < 1e-9,
        "{at}: rows {sum}, total {}",
        cash.total
    );
    assert_eq!(
        cash.total, game.gs.sim.pending_cashout,
        "{at}: the total is what Cash Out pays"
    );
    assert_eq!(
        cash.rows.first().map(|r| r.kind),
        Some(CashOutKind::Blind),
        "{at}"
    );
    let order: Vec<_> = cash.rows.iter().map(|r| r.kind as u8).collect();
    assert!(order.is_sorted(), "{at}: rows out of order {:?}", cash.rows);
}

/// The discard's money is what it paid, its destroyed cards left the run, and the rest went
/// to the discard pile.
fn check_discard(before: &Game, game: &Game, discard: &DiscardTrace, selected: &[u32], at: &str) {
    assert!(!discard.hook, "{at}");
    assert_eq!(discard.cards, selected, "{at}: the discarded cards");
    let paid: f64 = discard.events.iter().filter_map(|e| e.dollars).sum();
    let cost = before
        .gs
        .modifiers
        .get("discard_cost")
        .and_then(|v| v.as_num())
        .unwrap_or(0.0);
    let gained = game.gs.dollars - before.gs.dollars;
    assert!(
        (gained - (paid - cost)).abs() < 1e-9,
        "{at}: {paid} in events, {gained} paid"
    );
    for &id in &discard.cards {
        let destroyed = discard
            .events
            .iter()
            .any(|e| e.kind == DiscardKind::Destroyed && e.card == id);
        let in_pile = game
            .gs
            .areas
            .get(AreaId::Discard)
            .iter()
            .any(|c| c.sort_id == id);
        assert_eq!(in_pile, !destroyed, "{at}: card {id} destroyed {destroyed}");
        assert_eq!(
            game.gs.areas.locate(id).is_some(),
            !destroyed,
            "{at}: card {id}"
        );
    }
}

#[test]
fn recorded_plays_account_for_their_score_and_change_nothing() {
    let mut rng = Rng(0x5C0E_E7E5);
    let mut plays = 0;
    let (mut discards, mut cash_outs) = (0, 0);
    let mut kinds = std::collections::BTreeSet::new();
    let mut rows = std::collections::BTreeSet::new();
    for n in 0..200 {
        let mut game = seeded_run(&mut rng, n);
        let mut twin = game.clone();
        game.set_record_scoring(true);
        for step in 0..400 {
            if game.gs.phase == jackdaw_core::state::Phase::GameOver {
                break;
            }
            let mut taken = None;
            for _ in 0..20 {
                let Some(action) = choose(&mut rng, &game) else {
                    break;
                };
                let selected: Vec<u32> = match &action {
                    Action::PlayHand(cards) | Action::Discard(cards) => cards
                        .iter()
                        .map(|&i| game.gs.areas.hand()[i].sort_id)
                        .collect(),
                    _ => Vec::new(),
                };
                let before = game.clone();
                match game.step(&action) {
                    Ok(()) => {
                        taken = Some((action, selected, before));
                        break;
                    }
                    Err(StepError::Illegal(_)) => continue,
                    Err(e) => panic!("run {n} step {step}: {e}"),
                }
            }
            let Some((action, selected, before)) = taken else {
                break;
            };
            twin.step(&action).unwrap();
            assert_eq!(game.snapshot(), twin.snapshot(), "run {n} step {step}");
            assert!(twin.last_play().is_none(), "the twin doesn't record");
            assert!(twin.last_discard().is_none() && twin.last_cash_out().is_none());
            let at = format!("run {n} step {step} {action:?}");
            match (&action, game.last_discard()) {
                (Action::Discard(_), Some(d)) => {
                    // Selection order is the hand's: indices come sorted.
                    check_discard(&before, &game, d, &selected, &at);
                    kinds.extend(d.events.iter().map(|e| e.kind.name()));
                    discards += 1;
                }
                (Action::Discard(_), None) => panic!("{at}: no discard trace"),
                (Action::PlayHand(_), Some(d)) => assert!(d.hook, "{at}: The Hook's"),
                (_, Some(_)) => panic!("{at}: a discard trace without a discard"),
                (_, None) => {}
            }
            let ended =
                before.gs.phase == Phase::SelectingHand && game.gs.phase == Phase::RoundEval;
            match game.last_cash_out() {
                Some(c) => {
                    assert!(ended, "{at}: a cash out without a round's end");
                    check_cash_out(&game, c, &at);
                    rows.extend(c.rows.iter().map(|r| r.kind.name()));
                    cash_outs += 1;
                }
                None => assert!(!ended, "{at}: a round ended without a cash out"),
            }
            match (&action, game.last_play()) {
                (Action::PlayHand(_), Some(play)) => {
                    check_play(&game, play, &selected, &at);
                    kinds.extend(play.events.iter().map(|e| e.kind.name()));
                    plays += 1;
                }
                (Action::PlayHand(_), None) => panic!("{at}: no trace"),
                (_, Some(_)) => panic!("{at}: a trace without a play"),
                (_, None) => {}
            }
        }
    }
    assert!(plays > 800, "only {plays} plays");
    assert!(discards > 250, "only {discards} discards");
    assert!(cash_outs > 80, "only {cash_outs} cash outs");
    for row in ["blind", "hands", "discards", "joker", "tag", "interest"] {
        assert!(
            rows.contains(row),
            "no {row} row in {cash_outs} cash outs: {rows:?}"
        );
    }
    for kind in [
        "hand",
        "card",
        "joker",
        "edition",
        "held",
        "retrigger",
        "destroyed",
        "plasma",
    ] {
        assert!(
            kinds.contains(kind),
            "no {kind} event in {plays} plays: {kinds:?}"
        );
    }
}

#[test]
fn recording_off_keeps_no_trace() {
    let mut rng = Rng(7);
    let mut game = seeded_run(&mut rng, 3);
    game.set_record_scoring(true);
    game.step(&Action::SelectBlind).unwrap();
    game.step(&Action::PlayHand(vec![0, 1])).unwrap();
    assert!(game.last_play().is_some());
    game.set_record_scoring(false);
    assert!(game.last_play().is_none());
    game.step(&Action::PlayHand(vec![0])).unwrap();
    assert!(game.last_play().is_none());
}

#[test]
fn recording_off_keeps_no_discard_or_cash_out() {
    let mut rng = Rng(11);
    let mut game = seeded_run(&mut rng, 5);
    game.set_record_scoring(true);
    game.step(&Action::SelectBlind).unwrap();
    game.step(&Action::Discard(vec![0, 1])).unwrap();
    assert!(game.last_discard().is_some());
    game.step(&Action::PlayHand(vec![0])).unwrap();
    assert!(
        game.last_discard().is_none(),
        "a play clears the last discard"
    );
    game.set_record_scoring(false);
    game.step(&Action::Discard(vec![0])).unwrap();
    assert!(game.last_discard().is_none());
}

fn run(back: &str, stake: u8, seed: &str) -> Game {
    let spec = RunSpec {
        back: center_by_key(back).unwrap(),
        stake,
        seed: seed.to_owned(),
        challenge: None,
    };
    let mut game = Game::new_run(&spec).unwrap();
    game.set_record_scoring(true);
    game
}

fn add_joker(game: &mut Game, key: &str) -> u32 {
    let add = AddSpec::new(AddKey::Joker(center_by_key(key).unwrap()));
    game.debug_add(&add).unwrap()
}

/// Trading Card (card.lua:2802-2812): a first discard of one card pays $3 and destroys it.
#[test]
fn trading_card_pays_and_destroys_the_card() {
    let mut game = run("b_red", 1, "TRADE");
    let trading = add_joker(&mut game, "j_trading");
    game.step(&Action::SelectBlind).unwrap();
    let card = game.gs.areas.hand()[0].sort_id;
    let dollars = game.gs.dollars;
    game.step(&Action::Discard(vec![0])).unwrap();
    let d = game.last_discard().expect("a discard trace");
    assert_eq!(d.cards, vec![card]);
    assert_eq!(d.events.len(), 2, "{:?}", d.events);
    let (pay, gone) = (&d.events[0], &d.events[1]);
    assert_eq!(
        (pay.kind, pay.card, pay.target),
        (DiscardKind::Joker, trading, Some(card))
    );
    assert_eq!(pay.dollars, Some(3.0));
    assert_eq!(
        (gone.kind, gone.card, gone.shattered),
        (DiscardKind::Destroyed, card, false)
    );
    assert_eq!(game.gs.dollars, dollars + 3.0);
    assert!(
        game.gs.areas.locate(card).is_none(),
        "the card left the run"
    );
    // The round's second discard is an ordinary one.
    let other = game.gs.areas.hand()[0].sort_id;
    game.step(&Action::Discard(vec![0])).unwrap();
    let d = game.last_discard().unwrap();
    assert!(d.events.is_empty(), "{:?}", d.events);
    assert!(
        game.gs
            .areas
            .get(AreaId::Discard)
            .iter()
            .any(|c| c.sort_id == other)
    );
}

/// A discarded Purple Seal makes a Tarot when there's room (card.lua:2253-2268).
#[test]
fn purple_seal_says_plus_tarot() {
    let mut game = run("b_red", 1, "PURPLE");
    game.step(&Action::SelectBlind).unwrap();
    let mut add = AddSpec::new(AddKey::parse("S_A").unwrap());
    add.seal = Some(Seal::Purple);
    let card = game.debug_add(&add).unwrap();
    let i = game
        .gs
        .areas
        .hand()
        .iter()
        .position(|c| c.sort_id == card)
        .unwrap();
    game.step(&Action::Discard(vec![i])).unwrap();
    let d = game.last_discard().unwrap();
    let seal = d
        .events
        .iter()
        .find(|e| e.kind == DiscardKind::Seal)
        .expect("a seal event");
    assert_eq!((seal.card, seal.note), (card, Some(Note::PlusTarot)));
    assert_eq!(game.gs.areas.consumables().len(), 1);
}

/// Red Stake's Small Blind pays no reward (game.lua:2051-2052, blind.lua:84): the cash out's
/// blind row says so, and its money is the hands left and the interest.
#[test]
fn cash_out_rows_on_red_stake() {
    for (stake, reward) in [(1, 3.0), (2, 0.0)] {
        let mut game = run("b_red", stake, "CASHOUT");
        game.step(&Action::SelectBlind).unwrap();
        let need = game.gs.blind.as_ref().unwrap().chips;
        game.debug_set(SetField::Chips(need));
        game.debug_set(SetField::Money(12.0));
        game.step(&Action::PlayHand(vec![0])).unwrap();
        assert_eq!(game.gs.phase, Phase::RoundEval);
        let c = game.last_cash_out().expect("a cash out");
        let kinds: Vec<_> = c.rows.iter().map(|r| r.kind).collect();
        assert_eq!(
            kinds,
            vec![
                CashOutKind::Blind,
                CashOutKind::Hands,
                CashOutKind::Interest
            ],
            "{c:?}"
        );
        let blind = &c.rows[0];
        assert_eq!(blind.blind.map(|b| b.key()), Some("bl_small"));
        assert_eq!(
            (blind.dollars, blind.chips, blind.saved),
            (reward, Some(need), false)
        );
        let hands = &c.rows[1];
        assert_eq!(
            (hands.count, hands.per, hands.dollars),
            (Some(3.0), Some(1.0), 3.0)
        );
        let interest = &c.rows[2];
        assert_eq!(
            (interest.count, interest.per, interest.max, interest.dollars),
            (Some(2.0), Some(1.0), Some(5.0), 2.0)
        );
        assert_eq!(c.total, reward + 3.0 + 2.0);
        assert_eq!(c.total, game.gs.sim.pending_cashout);
    }
}

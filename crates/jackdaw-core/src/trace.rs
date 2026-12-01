//! What a step showed as it went, for replays:
//!
//! - how a played hand scored, step by step: the events `G.FUNCS.evaluate_play` shows as it
//!   goes (each card's, edition's and joker's chips and mult, retriggers, the boss's halving, a
//!   Glass Card shattering), with the hand's chips and mult after each ([`Game::last_play`]);
//! - what a discard did: the messages its jokers and seals show, and the cards it destroyed
//!   rather than discarded ([`Game::last_discard`]);
//! - what the round pays, row by row, as `G.FUNCS.evaluate_round` lists it on the cash-out
//!   screen ([`Game::last_cash_out`]).
//!
//! Recording is off unless asked for ([`Game::set_record_scoring`]). The trace lives beside
//! the run, not in it: snapshots, state hashes, observations and masks are the same with it
//! on, and a recorded step takes the same course as an unrecorded one.

use jackdaw_data::{BlindId, TagId};
use serde_json::{Map, Value, json};

use crate::area::AreaId;
use crate::game::Game;
use crate::hand_eval::HandType;
use crate::state::LastScore;

/// What a [`ScoreEvent`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreKind {
    /// A joker levels the hand up before it scores (Space Joker): the new level, and the
    /// hand's new base chips and mult.
    LevelUp,
    /// The hand's chips and mult as scoring starts: its base at the level it scores at.
    Hand,
    /// The boss changes them (The Flint halves both).
    Blind,
    /// A scoring card's own bonus: its chips, an enhancement's mult or x mult, a seal's money.
    Card,
    /// A card held in hand gives its bonus (a Steel Card's x mult).
    Held,
    /// An edition's bonus: a scoring card's, a joker's or a consumable's.
    Edition,
    /// A joker's effect, or a consumable's (Observatory's planets).
    Joker,
    /// A card scores, or a held card counts, again: a Red Seal or a joker repeats it.
    Retrigger,
    /// A scoring card the boss debuffs adds nothing.
    Debuffed,
    /// The boss doesn't allow the hand: it scores nothing.
    NotAllowed,
    /// Plasma Deck balances the chips and mult.
    Plasma,
    /// A scoring card is destroyed after the hand (a Glass Card shatters; Sixth Sense).
    Destroyed,
}

impl ScoreKind {
    pub fn name(self) -> &'static str {
        match self {
            ScoreKind::LevelUp => "level_up",
            ScoreKind::Hand => "hand",
            ScoreKind::Blind => "blind",
            ScoreKind::Card => "card",
            ScoreKind::Held => "held",
            ScoreKind::Edition => "edition",
            ScoreKind::Joker => "joker",
            ScoreKind::Retrigger => "retrigger",
            ScoreKind::Debuffed => "debuffed",
            ScoreKind::NotAllowed => "not_allowed",
            ScoreKind::Plasma => "plasma",
            ScoreKind::Destroyed => "destroyed",
        }
    }

    /// Whether the event sets the chips and mult outright, rather than adding to them.
    pub fn sets_score(self) -> bool {
        matches!(
            self,
            ScoreKind::LevelUp
                | ScoreKind::Hand
                | ScoreKind::Blind
                | ScoreKind::NotAllowed
                | ScoreKind::Plasma
        )
    }
}

/// One step of a hand's scoring.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreEvent {
    pub kind: ScoreKind,
    /// The card the event belongs to, where the game shows it (sort id): the scoring or held
    /// card for its own bonus, the joker for a joker's effect, the card with the Red Seal or
    /// the joker that repeats a card.
    pub card: Option<u32>,
    /// The card it happens to, when that's another one: the scoring or held card a joker acts
    /// on or a retrigger repeats, the joker Baseball Card boosts.
    pub target: Option<u32>,
    /// Chips added.
    pub chips: Option<f64>,
    /// Mult added.
    pub mult: Option<f64>,
    /// Mult multiplied.
    pub x_mult: Option<f64>,
    /// Money paid, after the hand.
    pub dollars: Option<f64>,
    /// Chips and mult traded places (`extra.swap`).
    pub swap: bool,
    /// The hand's level ([`ScoreKind::LevelUp`], [`ScoreKind::Hand`]).
    pub level: Option<f64>,
    /// The destroyed card was a Glass Card, and shattered.
    pub shattered: bool,
    /// The hand's chips after the event.
    pub hand_chips: f64,
    /// The hand's mult after the event.
    pub hand_mult: f64,
}

impl ScoreEvent {
    pub fn new(kind: ScoreKind, card: Option<u32>, hand_chips: f64, hand_mult: f64) -> Self {
        ScoreEvent {
            kind,
            card,
            target: None,
            chips: None,
            mult: None,
            x_mult: None,
            dollars: None,
            swap: false,
            level: None,
            shattered: false,
            hand_chips,
            hand_mult,
        }
    }

    pub fn target(mut self, id: u32) -> Self {
        self.target = Some(id);
        self
    }

    pub fn chips(mut self, x: f64) -> Self {
        self.chips = Some(x);
        self
    }

    pub fn mult(mut self, x: f64) -> Self {
        self.mult = Some(x);
        self
    }

    pub fn x_mult(mut self, x: f64) -> Self {
        self.x_mult = Some(x);
        self
    }

    pub fn dollars(mut self, x: f64) -> Self {
        self.dollars = Some(x);
        self
    }

    pub fn level(mut self, x: f64) -> Self {
        self.level = Some(x);
        self
    }

    pub fn swapped(mut self) -> Self {
        self.swap = true;
        self
    }

    pub fn shattered(mut self, glass: bool) -> Self {
        self.shattered = glass;
        self
    }

    /// The event as JSON: absent fields left out, non-finite numbers as `{"$f": ...}`.
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("kind".into(), self.kind.name().into());
        let ids = [("card", self.card), ("target", self.target)];
        for (k, v) in ids {
            if let Some(id) = v {
                m.insert(k.into(), id.into());
            }
        }
        let nums = [
            ("chips", self.chips),
            ("mult", self.mult),
            ("x_mult", self.x_mult),
            ("dollars", self.dollars),
            ("level", self.level),
        ];
        for (k, v) in nums {
            if let Some(x) = v {
                m.insert(k.into(), number(x));
            }
        }
        if self.swap {
            m.insert("swap".into(), true.into());
        }
        if self.shattered {
            m.insert("shattered".into(), true.into());
        }
        m.insert("hand_chips".into(), number(self.hand_chips));
        m.insert("hand_mult".into(), number(self.hand_mult));
        Value::Object(m)
    }
}

/// A number as JSON: `{"$f": "inf" | "-inf" | "nan"}` when it isn't finite, as in snapshots.
fn number(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else if x.is_nan() {
        json!({"$f": "nan"})
    } else {
        json!({"$f": if x > 0.0 { "inf" } else { "-inf" }})
    }
}

/// A play's scoring, as recorded.
#[derive(Clone, Debug, PartialEq)]
pub struct PlayTrace {
    pub hand: HandType,
    /// The hand's level when it was played, before any level-up.
    pub level: f64,
    /// The played cards (sort ids), in play order.
    pub played: Vec<u32>,
    /// The cards that score, in play order: the hand's cards, every Stone Card, or all of them
    /// with Splash.
    pub scoring: Vec<u32>,
    pub events: Vec<ScoreEvent>,
    /// The view epoch ([`crate::card::Card::view_epoch`]) of each card the events can name,
    /// by sort id, as the play began: the player's view names a card by it even when the play
    /// destroyed it.
    pub epochs: Vec<(u32, u32)>,
}

impl PlayTrace {
    /// The view epoch card `sort_id` had as the play began, when it was in an area then.
    pub fn epoch_of(&self, sort_id: u32) -> Option<u32> {
        self.epochs
            .iter()
            .find(|&&(id, _)| id == sort_id)
            .map(|&(_, e)| e)
    }

    /// The play as JSON, with what it scored (the run's last score).
    pub fn to_json(&self, score: Option<&LastScore>) -> Value {
        let mut v = json!({
            "hand": self.hand.name(),
            "level": number(self.level),
            "played": self.played,
            "scoring": self.scoring,
            "events": self.events.iter().map(ScoreEvent::to_json).collect::<Vec<_>>(),
        });
        if let Some(s) = score {
            v["chips"] = number(s.chips);
            v["mult"] = number(s.mult);
            v["total"] = number(s.total);
            v["dollars"] = number(s.dollars);
            v["debuffed"] = s.debuffed.into();
        }
        v
    }
}

/// What a [`DiscardEvent`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscardKind {
    /// A joker's message: about a discarded card (`target`), or about the discard as a whole
    /// (Burnt Joker, Green Joker, Faceless Joker).
    Joker,
    /// A discarded card's seal: a Purple Seal makes a Tarot.
    Seal,
    /// A discarded card is destroyed rather than discarded (Trading Card).
    Destroyed,
}

impl DiscardKind {
    pub fn name(self) -> &'static str {
        match self {
            DiscardKind::Joker => "joker",
            DiscardKind::Seal => "seal",
            DiscardKind::Destroyed => "destroyed",
        }
    }
}

/// A message the game shows without a number: "Upgrade!", "Eaten!", "+1 Tarot".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Note {
    Upgrade,
    Eaten,
    PlusTarot,
}

impl Note {
    pub fn name(self) -> &'static str {
        match self {
            Note::Upgrade => "upgrade",
            Note::Eaten => "eaten",
            Note::PlusTarot => "plus_tarot",
        }
    }
}

/// One thing a discard showed, in the order `G.FUNCS.discard_cards_from_highlighted` shows
/// them: for each discarded card, its seal's message, then each joker's (`card_eval_status_text`
/// on the joker), then the card destroyed if a joker asked for it.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscardEvent {
    pub kind: DiscardKind,
    /// The card the message shows on (sort id): the joker (Blueprint or Brainstorm when one
    /// copies it), the card with the seal, the card destroyed.
    pub card: u32,
    /// The discarded card a joker's message is about, when it's about one.
    pub target: Option<u32>,
    /// Money paid: "$3".
    pub dollars: Option<f64>,
    /// Mult the joker lost: Green Joker's "-1 Mult" (negative).
    pub mult: Option<f64>,
    /// The joker's x mult now, "X1.5 Mult" (Hit the Road, Yorick), or what it lost, "-X0.01
    /// Mult" (Ramen, negative).
    pub x_mult: Option<f64>,
    /// A message without a number.
    pub note: Option<Note>,
    /// The destroyed card was a Glass Card, and shattered.
    pub shattered: bool,
}

impl DiscardEvent {
    pub fn new(kind: DiscardKind, card: u32) -> Self {
        DiscardEvent {
            kind,
            card,
            target: None,
            dollars: None,
            mult: None,
            x_mult: None,
            note: None,
            shattered: false,
        }
    }

    /// A joker's message, shown on `card`.
    pub fn joker(card: u32, target: Option<u32>) -> Self {
        DiscardEvent {
            target,
            ..DiscardEvent::new(DiscardKind::Joker, card)
        }
    }

    pub fn dollars(mut self, x: f64) -> Self {
        self.dollars = Some(x);
        self
    }

    pub fn mult(mut self, x: f64) -> Self {
        self.mult = Some(x);
        self
    }

    pub fn x_mult(mut self, x: f64) -> Self {
        self.x_mult = Some(x);
        self
    }

    pub fn note(mut self, n: Note) -> Self {
        self.note = Some(n);
        self
    }

    /// The event as JSON: absent fields left out.
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("kind".into(), self.kind.name().into());
        m.insert("card".into(), self.card.into());
        if let Some(t) = self.target {
            m.insert("target".into(), t.into());
        }
        let nums = [
            ("dollars", self.dollars),
            ("mult", self.mult),
            ("x_mult", self.x_mult),
        ];
        for (k, v) in nums {
            if let Some(x) = v {
                m.insert(k.into(), number(x));
            }
        }
        if let Some(n) = self.note {
            m.insert("note".into(), n.name().into());
        }
        if self.shattered {
            m.insert("shattered".into(), true.into());
        }
        Value::Object(m)
    }
}

/// A discard, as recorded: The Hook's as well as the player's.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscardTrace {
    /// The discarded cards (sort ids), in the order they go.
    pub cards: Vec<u32>,
    /// The Hook discarded them, as a hand was played.
    pub hook: bool,
    pub events: Vec<DiscardEvent>,
}

impl DiscardTrace {
    pub fn to_json(&self) -> Value {
        json!({
            "cards": self.cards,
            "hook": self.hook,
            "events": self.events.iter().map(DiscardEvent::to_json).collect::<Vec<_>>(),
        })
    }
}

/// What a [`CashOutRow`] pays for: the rows of the cash-out screen, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CashOutKind {
    /// The blind's reward (none when a stake takes it away, or when Mr. Bones saved the run).
    Blind,
    /// Each hand left.
    Hands,
    /// Each discard left (Green Deck).
    Discards,
    /// A joker's money at the end of the round (Golden Joker, Rocket, Cloud 9...).
    Joker,
    /// A tag's (Investment Tag).
    Tag,
    /// Interest on the money held.
    Interest,
}

impl CashOutKind {
    pub fn name(self) -> &'static str {
        match self {
            CashOutKind::Blind => "blind",
            CashOutKind::Hands => "hands",
            CashOutKind::Discards => "discards",
            CashOutKind::Joker => "joker",
            CashOutKind::Tag => "tag",
            CashOutKind::Interest => "interest",
        }
    }
}

/// One row of the cash-out screen (`add_round_eval_row`, common_events.lua:927-1100).
#[derive(Clone, Debug, PartialEq)]
pub struct CashOutRow {
    pub kind: CashOutKind,
    pub dollars: f64,
    /// [`CashOutKind::Blind`]: the blind, and the score it asked for.
    pub blind: Option<BlindId>,
    pub chips: Option<f64>,
    /// [`CashOutKind::Blind`]: the blind wasn't beaten, and Mr. Bones saved the run.
    pub saved: bool,
    /// Hands or discards left; the interest's multiples of $5 held.
    pub count: Option<f64>,
    /// Money for each hand or discard left, or for each $5 held.
    pub per: Option<f64>,
    /// [`CashOutKind::Interest`]: the most interest pays.
    pub max: Option<f64>,
    /// [`CashOutKind::Joker`]: the joker (sort id).
    pub card: Option<u32>,
    /// [`CashOutKind::Tag`]: the tag.
    pub tag: Option<TagId>,
}

impl CashOutRow {
    pub fn new(kind: CashOutKind, dollars: f64) -> Self {
        CashOutRow {
            kind,
            dollars,
            blind: None,
            chips: None,
            saved: false,
            count: None,
            per: None,
            max: None,
            card: None,
            tag: None,
        }
    }

    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("kind".into(), self.kind.name().into());
        m.insert("dollars".into(), number(self.dollars));
        if let Some(b) = self.blind {
            m.insert("blind".into(), b.key().into());
        }
        let nums = [
            ("chips", self.chips),
            ("count", self.count),
            ("per", self.per),
            ("max", self.max),
        ];
        for (k, v) in nums {
            if let Some(x) = v {
                m.insert(k.into(), number(x));
            }
        }
        if self.saved {
            m.insert("saved".into(), true.into());
        }
        if let Some(c) = self.card {
            m.insert("card".into(), c.into());
        }
        if let Some(t) = self.tag {
            m.insert("tag".into(), t.key().into());
        }
        Value::Object(m)
    }
}

/// A round's cash out, as recorded when the round ended: its rows and what they add up to,
/// the Cash Out button's money.
#[derive(Clone, Debug, PartialEq)]
pub struct CashOutTrace {
    pub rows: Vec<CashOutRow>,
    pub total: f64,
}

impl CashOutTrace {
    pub fn to_json(&self) -> Value {
        json!({
            "rows": self.rows.iter().map(CashOutRow::to_json).collect::<Vec<_>>(),
            "total": number(self.total),
        })
    }
}

/// The recorder: whether it's on, and what the last step played, discarded and paid.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScoreTrace {
    pub enabled: bool,
    pub play: Option<PlayTrace>,
    pub discard: Option<DiscardTrace>,
    pub cash_out: Option<CashOutTrace>,
}

impl ScoreTrace {
    /// Forget the last step's records, as a new step starts.
    pub fn clear(&mut self) {
        self.play = None;
        self.discard = None;
        self.cash_out = None;
    }
}

impl Game {
    /// Record how each played hand scores ([`Game::last_play`]), what each discard does
    /// ([`Game::last_discard`]) and what each round pays ([`Game::last_cash_out`]). Off by
    /// default.
    pub fn set_record_scoring(&mut self, on: bool) {
        self.trace.enabled = on;
        if !on {
            self.trace.clear();
        }
    }

    pub fn record_scoring(&self) -> bool {
        self.trace.enabled
    }

    /// How the hand the last step played scored, when recording was on; `None` after a step
    /// that played no hand.
    pub fn last_play(&self) -> Option<&PlayTrace> {
        self.trace.play.as_ref()
    }

    /// What the last step's discard showed, when recording was on: the player's, or The
    /// Hook's as a hand was played. `None` after a step that discarded nothing.
    pub fn last_discard(&self) -> Option<&DiscardTrace> {
        self.trace.discard.as_ref()
    }

    /// What the round the last step ended pays, row by row, when recording was on; `None`
    /// after a step that ended no round.
    pub fn last_cash_out(&self) -> Option<&CashOutTrace> {
        self.trace.cash_out.as_ref()
    }

    /// Start recording a discard, when recording is on.
    pub(crate) fn trace_discard(&mut self, cards: &[u32], hook: bool) {
        if self.trace.enabled {
            self.trace.discard = Some(DiscardTrace {
                cards: cards.to_vec(),
                hook,
                events: Vec::new(),
            });
        }
    }

    /// Record a discard's event, when recording is on: `make` runs only then.
    #[inline]
    pub(crate) fn record_discard(&mut self, make: impl FnOnce() -> DiscardEvent) {
        if self.trace.enabled
            && let Some(d) = self.trace.discard.as_mut()
        {
            d.events.push(make());
        }
    }

    /// Start recording a round's cash out, when recording is on.
    pub(crate) fn trace_cash_out(&mut self) {
        if self.trace.enabled {
            self.trace.cash_out = Some(CashOutTrace {
                rows: Vec::new(),
                total: 0.0,
            });
        }
    }

    /// Record a cash-out row, when recording is on: `make` runs only then.
    #[inline]
    pub(crate) fn record_cash_out(&mut self, make: impl FnOnce() -> CashOutRow) {
        if self.trace.enabled
            && let Some(c) = self.trace.cash_out.as_mut()
        {
            c.rows.push(make());
        }
    }

    /// Record what the cash out adds up to, when recording is on.
    pub(crate) fn record_cash_out_total(&mut self, total: f64) {
        if let Some(c) = self.trace.cash_out.as_mut() {
            c.total = total;
        }
    }

    /// Start recording a play, when recording is on.
    pub(crate) fn trace_play(&mut self, hand: HandType, played: &[u32], scoring: &[u32]) {
        if self.trace.enabled {
            let areas = &self.gs.areas;
            let epochs = [
                AreaId::Play,
                AreaId::Hand,
                AreaId::Jokers,
                AreaId::Consumables,
            ]
            .into_iter()
            .flat_map(|a| areas.get(a).iter().map(|c| (c.sort_id, c.view_epoch)))
            .collect();
            self.trace.play = Some(PlayTrace {
                hand,
                level: self.gs.hand(hand).level,
                played: played.to_vec(),
                scoring: scoring.to_vec(),
                events: Vec::new(),
                epochs,
            });
        }
    }

    /// Record an event of the play, when recording is on: `make` runs only then.
    #[inline]
    pub(crate) fn record(&mut self, make: impl FnOnce() -> ScoreEvent) {
        if self.trace.enabled
            && let Some(p) = self.trace.play.as_mut()
        {
            p.events.push(make());
        }
    }
}

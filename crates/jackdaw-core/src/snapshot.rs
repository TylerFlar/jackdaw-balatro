//! Canonical snapshots (`docs/snapshot-schema.md`): `GameState` to and from JSON.
//!
//! The snapshot is the save format, the state the parity checks hash, and `Game.to_dict()`.
//! Import is strict: unknown keys, missing keys and malformed values are errors, so a field the
//! Rust state doesn't hold can't be dropped silently. Non-finite numbers appear in JSON text as
//! `{"$f": "inf" | "-inf" | "nan"}`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use jackdaw_data::{
    BlindId, CenterId, CenterSet, TagId, blind_by_key, card_by_key, center_by_key, tag_by_key,
};
use serde_json::{Map, Value, json};

use crate::area::AreaId;
use crate::card::{
    Ability, Base, Card, Edition, EditionKind, Extra, ExtraVal, Facing, Rank, Seal, Suit,
};
use crate::hand_eval::HandType;
use crate::rng::Rng;
use crate::state::{
    Areas, BlindSlot, BlindState, BossCounts, CenterBits, ConsumeableUsage, CurrentRound,
    GameState, HandSort, HandState, HeldTag, LastScore, LuaValue, PackState, Phase, RoundBonus,
    RoundResets, Sets, SimState, StartingParams,
};

pub const SCHEMA: &str = "jackdaw.snapshot/1";

/// A snapshot that can't be imported.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotError(pub String);

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "snapshot: {}", self.0)
    }
}

impl std::error::Error for SnapshotError {}

type Result<T> = std::result::Result<T, SnapshotError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(SnapshotError(msg.into()))
}

// ---------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------

/// A number as JSON: finite values as numbers (integral ones as integers), the rest as
/// `{"$f": ...}`.
pub fn num(x: f64) -> Value {
    if x.is_nan() {
        json!({"$f": "nan"})
    } else if x.is_infinite() {
        json!({"$f": if x > 0.0 { "inf" } else { "-inf" }})
    } else if x == x.trunc() && x.abs() < 9_007_199_254_740_992.0 {
        json!(x as i64)
    } else {
        json!(x)
    }
}

pub(crate) fn opt_num(x: Option<f64>) -> Value {
    x.map_or(Value::Null, num)
}

pub(crate) fn as_num(v: &Value, path: &str) -> Result<f64> {
    if let Some(x) = v.as_f64() {
        return Ok(x);
    }
    if let Some(Value::String(s)) = v.as_object().and_then(|o| o.get("$f")) {
        return Ok(match s.as_str() {
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            "nan" => f64::NAN,
            other => return err(format!("{path}: bad non-finite marker {other:?}")),
        });
    }
    err(format!("{path}: expected a number, got {v}"))
}

// ---------------------------------------------------------------------------
// Reading helpers
// ---------------------------------------------------------------------------

/// A JSON object whose keys must all be consumed.
struct Obj<'a> {
    map: &'a Map<String, Value>,
    path: String,
    seen: BTreeSet<&'a str>,
}

impl<'a> Obj<'a> {
    fn new(v: &'a Value, path: &str) -> Result<Obj<'a>> {
        match v.as_object() {
            Some(map) => Ok(Obj {
                map,
                path: path.to_owned(),
                seen: BTreeSet::new(),
            }),
            None => err(format!("{path}: expected an object, got {v}")),
        }
    }

    fn field(&mut self, key: &'a str) -> Result<&'a Value> {
        self.seen.insert(key);
        self.map
            .get(key)
            .ok_or_else(|| SnapshotError(format!("{}: missing key {key:?}", self.path)))
    }

    fn opt(&mut self, key: &'a str) -> Option<&'a Value> {
        self.seen.insert(key);
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn sub(&self, key: &str) -> String {
        format!("{}.{key}", self.path)
    }

    fn num(&mut self, key: &'a str) -> Result<f64> {
        let p = self.sub(key);
        as_num(self.field(key)?, &p)
    }

    fn opt_num(&mut self, key: &'a str) -> Result<Option<f64>> {
        let p = self.sub(key);
        self.opt(key).map(|v| as_num(v, &p)).transpose()
    }

    fn bool(&mut self, key: &'a str) -> Result<bool> {
        let p = self.sub(key);
        self.field(key)?
            .as_bool()
            .ok_or_else(|| SnapshotError(format!("{p}: expected a boolean")))
    }

    fn str(&mut self, key: &'a str) -> Result<&'a str> {
        let p = self.sub(key);
        self.field(key)?
            .as_str()
            .ok_or_else(|| SnapshotError(format!("{p}: expected a string")))
    }

    fn opt_str(&mut self, key: &'a str) -> Result<Option<&'a str>> {
        let p = self.sub(key);
        match self.opt(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(Some)
                .ok_or_else(|| SnapshotError(format!("{p}: expected a string"))),
        }
    }

    fn arr(&mut self, key: &'a str) -> Result<&'a Vec<Value>> {
        let p = self.sub(key);
        self.field(key)?
            .as_array()
            .ok_or_else(|| SnapshotError(format!("{p}: expected an array")))
    }

    fn done(self) -> Result<()> {
        for k in self.map.keys() {
            if !self.seen.contains(k.as_str()) {
                return err(format!("{}: unknown key {k:?}", self.path));
            }
        }
        Ok(())
    }
}

fn center(key: &str, path: &str) -> Result<CenterId> {
    center_by_key(key).ok_or_else(|| SnapshotError(format!("{path}: unknown center {key:?}")))
}

fn blind(key: &str, path: &str) -> Result<BlindId> {
    blind_by_key(key).ok_or_else(|| SnapshotError(format!("{path}: unknown blind {key:?}")))
}

fn tag(key: &str, path: &str) -> Result<TagId> {
    tag_by_key(key).ok_or_else(|| SnapshotError(format!("{path}: unknown tag {key:?}")))
}

fn hand_type(name: &str, path: &str) -> Result<HandType> {
    HandType::from_name(name).ok_or_else(|| SnapshotError(format!("{path}: unknown hand {name:?}")))
}

fn suit(name: &str, path: &str) -> Result<Suit> {
    Suit::from_name(name).ok_or_else(|| SnapshotError(format!("{path}: unknown suit {name:?}")))
}

fn rank(name: &str, path: &str) -> Result<Rank> {
    Rank::from_name(name).ok_or_else(|| SnapshotError(format!("{path}: unknown rank {name:?}")))
}

fn phase(name: &str, path: &str) -> Result<Phase> {
    Phase::from_name(name).ok_or_else(|| SnapshotError(format!("{path}: unknown phase {name:?}")))
}

fn lua_value(v: &Value, path: &str) -> Result<LuaValue> {
    Ok(match v {
        Value::Bool(b) => LuaValue::Bool(*b),
        Value::Number(_) => LuaValue::Num(as_num(v, path)?),
        Value::String(s) => LuaValue::Str(s.clone()),
        Value::Object(map) if map.contains_key("$f") => LuaValue::Num(as_num(v, path)?),
        Value::Object(map) => LuaValue::Table(
            map.iter()
                .map(|(k, v)| Ok((k.clone(), lua_value(v, &format!("{path}.{k}"))?)))
                .collect::<Result<_>>()?,
        ),
        _ => return err(format!("{path}: unsupported value {v}")),
    })
}

fn lua_value_json(v: &LuaValue) -> Value {
    match v {
        LuaValue::Bool(b) => json!(b),
        LuaValue::Num(x) => num(*x),
        LuaValue::Str(s) => json!(s),
        LuaValue::Table(t) => Value::Object(
            t.iter()
                .map(|(k, v)| (k.clone(), lua_value_json(v)))
                .collect(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------

fn extra_json(extra: &Extra) -> Value {
    match extra {
        Extra::Nil => Value::Null,
        Extra::Num(x) => num(*x),
        Extra::Str(s) => json!(s),
        Extra::Table(t) => Value::Object(
            t.entries()
                .map(|(k, v)| {
                    let v = match v {
                        ExtraVal::Num(x) => num(*x),
                        ExtraVal::Str(s) => json!(s),
                        ExtraVal::Bool(b) => json!(b),
                    };
                    (k.to_owned(), v)
                })
                .collect(),
        ),
    }
}

/// A snapshot's string in an `ability.extra` table as a `'static` one: the center's own value
/// (the game never writes another), else a leaked copy.
fn static_str(own: Option<&ExtraVal>, s: &str) -> &'static &'static str {
    match own {
        Some(ExtraVal::Str(st)) if ***st == *s => st,
        _ => Box::leak(Box::new(&*Box::leak(s.to_owned().into_boxed_str()))),
    }
}

/// `ability.extra` from a snapshot, checked against the center's config shape (the game never
/// adds keys to it, so the keys come from the center).
fn extra_from(v: Option<&Value>, center: CenterId, path: &str) -> Result<Extra> {
    let base = Extra::from_config(center.get().config("extra"));
    let Some(v) = v else {
        return Ok(Extra::Nil);
    };
    match v {
        Value::String(s) => match base {
            Extra::Str(st) if st == s.as_str() => Ok(Extra::Str(st)),
            _ => err(format!(
                "{path}: string extra {s:?} differs from the center's"
            )),
        },
        Value::Object(map) if !map.contains_key("$f") => {
            let Extra::Table(mut table) = base else {
                return err(format!("{path}: table extra on a center without one"));
            };
            let mut keys: Vec<&str> = table.entries().map(|(k, _)| k).collect();
            keys.sort_unstable();
            let mut got: Vec<&str> = map.keys().map(String::as_str).collect();
            got.sort_unstable();
            if keys != got {
                return err(format!(
                    "{path}: extra keys {got:?} differ from the center's {keys:?}"
                ));
            }
            for (k, val) in map {
                let p = format!("{path}.{k}");
                let ev = match val {
                    Value::String(s) => ExtraVal::Str(static_str(table.get(k), s)),
                    Value::Bool(b) => ExtraVal::Bool(*b),
                    other => ExtraVal::Num(as_num(other, &p)?),
                };
                table.set(k, ev);
            }
            Ok(Extra::Table(table))
        }
        other => Ok(Extra::Num(as_num(other, path)?)),
    }
}

pub(crate) fn ability_json(c: &Card) -> Value {
    let a = &c.ability;
    let mut m = Map::new();
    for (k, v) in [
        ("mult", a.mult),
        ("h_mult", a.h_mult),
        ("h_x_mult", a.h_x_mult),
        ("h_dollars", a.h_dollars),
        ("p_dollars", a.p_dollars),
        ("t_mult", a.t_mult),
        ("t_chips", a.t_chips),
        ("x_mult", a.x_mult),
        ("h_size", a.h_size),
        ("d_size", a.d_size),
        ("extra_value", a.extra_value),
        ("perma_bonus", a.perma_bonus),
        ("bonus", a.bonus),
        ("hands_played_at_create", a.hands_played_at_create),
    ] {
        m.insert(k.to_owned(), num(v));
    }
    m.insert("extra".to_owned(), extra_json(&a.extra));
    m.insert(
        "forced_selection".to_owned(),
        if a.forced_selection {
            json!(true)
        } else {
            Value::Null
        },
    );
    for (k, v) in [
        ("invis_rounds", a.invis_rounds),
        ("caino_xmult", a.caino_xmult),
        ("yorick_discards", a.yorick_discards),
        ("burnt_hand", a.burnt_hand),
        ("loyalty_remaining", a.loyalty_remaining),
    ] {
        if let Some(x) = v.get() {
            m.insert(k.to_owned(), num(x));
        }
    }
    if let Some(h) = a.to_do_poker_hand {
        m.insert("to_do_poker_hand".to_owned(), json!(h.name()));
    }
    if a.couponed {
        m.insert("couponed".to_owned(), json!(true));
    }
    if a.played_this_ante {
        m.insert("played_this_ante".to_owned(), json!(true));
    }
    if a.perma_debuff {
        m.insert("perma_debuff".to_owned(), json!(true));
    }
    if a.queue_negative_removal {
        m.insert("queue_negative_removal".to_owned(), json!(true));
    }
    Value::Object(m)
}

pub(crate) fn ability_from(v: &Value, center: CenterId, path: &str) -> Result<Ability> {
    let mut o = Obj::new(v, path)?;
    let mut a = Ability {
        mult: o.num("mult")?,
        h_mult: o.num("h_mult")?,
        h_x_mult: o.num("h_x_mult")?,
        h_dollars: o.num("h_dollars")?,
        p_dollars: o.num("p_dollars")?,
        t_mult: o.num("t_mult")?,
        t_chips: o.num("t_chips")?,
        x_mult: o.num("x_mult")?,
        h_size: o.num("h_size")?,
        d_size: o.num("d_size")?,
        extra_value: o.num("extra_value")?,
        perma_bonus: o.num("perma_bonus")?,
        bonus: o.num("bonus")?,
        hands_played_at_create: o.num("hands_played_at_create")?,
        ..Ability::default()
    };
    let p = o.sub("extra");
    a.extra = extra_from(o.opt("extra"), center, &p)?;
    a.forced_selection = match o.opt("forced_selection") {
        None => false,
        Some(Value::Bool(true)) => true,
        Some(other) => return err(format!("{path}.forced_selection: unexpected {other}")),
    };
    a.invis_rounds = o.opt_num("invis_rounds")?.into();
    a.caino_xmult = o.opt_num("caino_xmult")?.into();
    a.yorick_discards = o.opt_num("yorick_discards")?.into();
    a.burnt_hand = o.opt_num("burnt_hand")?.into();
    a.loyalty_remaining = o.opt_num("loyalty_remaining")?.into();
    let p = o.sub("to_do_poker_hand");
    a.to_do_poker_hand = o
        .opt_str("to_do_poker_hand")?
        .map(|h| hand_type(h, &p))
        .transpose()?;
    a.couponed = o.opt("couponed").and_then(Value::as_bool).unwrap_or(false);
    a.played_this_ante = o
        .opt("played_this_ante")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    a.perma_debuff = o
        .opt("perma_debuff")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    a.queue_negative_removal = o
        .opt("queue_negative_removal")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    o.done()?;
    Ok(a)
}

fn edition_json(e: &Option<Edition>) -> Value {
    let Some(e) = e else {
        return Value::Null;
    };
    let mut m = Map::new();
    m.insert(e.kind.name().to_owned(), json!(true));
    m.insert("type".to_owned(), json!(e.kind.name()));
    if let Some(x) = e.chips.get() {
        m.insert("chips".to_owned(), num(x));
    }
    if let Some(x) = e.mult.get() {
        m.insert("mult".to_owned(), num(x));
    }
    if let Some(x) = e.x_mult.get() {
        m.insert("x_mult".to_owned(), num(x));
    }
    Value::Object(m)
}

fn edition_from(v: Option<&Value>, path: &str) -> Result<Option<Edition>> {
    let Some(v) = v else { return Ok(None) };
    let mut o = Obj::new(v, path)?;
    let kind_name = o.str("type")?;
    let kind = EditionKind::from_name(kind_name)
        .ok_or_else(|| SnapshotError(format!("{path}: unknown edition {kind_name:?}")))?;
    if !o.bool(kind.name())? {
        return err(format!("{path}: edition flag {} is false", kind.name()));
    }
    let e = Edition {
        kind,
        chips: o.opt_num("chips")?.into(),
        mult: o.opt_num("mult")?.into(),
        x_mult: o.opt_num("x_mult")?.into(),
    };
    o.done()?;
    Ok(Some(e))
}

/// A card as a snapshot object.
pub fn card_json(c: &Card) -> Value {
    let base = c.base.as_ref().map_or(Value::Null, |b| {
        json!({
            "suit": b.suit.name(),
            "value": b.value.name(),
            "id": b.id(),
            "nominal": num(b.nominal()),
            "suit_nominal": num(b.suit_nominal()),
            "suit_nominal_original": num(b.suit_nominal_original),
            "face_nominal": num(b.face_nominal()),
            "original_value": b.original_value.map(Rank::name),
            "times_played": num(b.times_played),
        })
    });
    json!({
        "sort_id": c.sort_id,
        "center": c.center.key(),
        "front": c.base.as_ref().map(|b| b.front.get().key),
        "base": base,
        "ability": ability_json(c),
        "edition": edition_json(&c.edition),
        "seal": c.seal.map(Seal::name),
        "debuff": c.debuff,
        "added_to_deck": c.added_to_deck,
        "facing": match c.facing { Facing::Front => "front", Facing::Back => "back" },
        "costs": {
            "base_cost": num(c.base_cost),
            "extra_cost": num(c.extra_cost),
            "cost": num(c.cost),
            "sell_cost": num(c.sell_cost),
        },
        "stickers": {
            "eternal": c.ability.eternal,
            "perishable": c.ability.perishable,
            "perish_tally": if c.ability.perishable { opt_num(c.ability.perish_tally.get()) } else { Value::Null },
            "rental": c.ability.rental,
            "pinned": c.pinned,
        },
    })
}

/// A card from a snapshot object.
pub fn card_from(v: &Value, path: &str) -> Result<Card> {
    let mut o = Obj::new(v, path)?;
    let sort_id = o.num("sort_id")? as u32;
    let p = o.sub("center");
    let center = center(o.str("center")?, &p)?;
    let front = o.opt_str("front")?;
    let base = match o.opt("base") {
        None => None,
        Some(bv) => {
            let bp = o.sub("base");
            let mut b = Obj::new(bv, &bp)?;
            let s = suit(b.str("suit")?, &bp)?;
            let value = rank(b.str("value")?, &bp)?;
            let original_value = b
                .opt_str("original_value")?
                .map(|r| rank(r, &bp))
                .transpose()?;
            let front_key =
                front.ok_or_else(|| SnapshotError(format!("{path}: base without front")))?;
            let front_id = card_by_key(front_key)
                .ok_or_else(|| SnapshotError(format!("{path}: unknown front {front_key:?}")))?;
            let base = Base {
                front: front_id,
                suit: s,
                value,
                suit_nominal_original: b.num("suit_nominal_original")?,
                original_value,
                times_played: b.num("times_played")?,
            };
            // Derived fields must agree with the suit and rank.
            for (k, want) in [
                ("id", f64::from(base.id())),
                ("nominal", base.nominal()),
                ("suit_nominal", base.suit_nominal()),
                ("face_nominal", base.face_nominal()),
            ] {
                let got = b.num(k)?;
                if got != want {
                    return err(format!(
                        "{bp}.{k}: {got} disagrees with {}/{}",
                        s.name(),
                        value.name()
                    ));
                }
            }
            if base.front != Base::front_for(s, value) {
                return err(format!(
                    "{path}: front {front_key} disagrees with {}/{}",
                    s.name(),
                    value.name()
                ));
            }
            b.done()?;
            Some(base)
        }
    };
    let ap = o.sub("ability");
    let mut ability = ability_from(o.field("ability")?, center, &ap)?;
    let ep = o.sub("edition");
    let edition = edition_from(o.opt("edition"), &ep)?;
    let sp = o.sub("seal");
    let seal = o
        .opt_str("seal")?
        .map(|s| {
            Seal::from_name(s).ok_or_else(|| SnapshotError(format!("{sp}: unknown seal {s:?}")))
        })
        .transpose()?;
    let debuff = o.bool("debuff")?;
    let added_to_deck = o.bool("added_to_deck")?;
    let facing = match o.str("facing")? {
        "front" => Facing::Front,
        "back" => Facing::Back,
        other => return err(format!("{path}.facing: {other:?}")),
    };
    let cp = o.sub("costs");
    let mut costs = Obj::new(o.field("costs")?, &cp)?;
    let (base_cost, extra_cost, cost, sell_cost) = (
        costs.num("base_cost")?,
        costs.num("extra_cost")?,
        costs.num("cost")?,
        costs.num("sell_cost")?,
    );
    costs.done()?;
    let stp = o.sub("stickers");
    let mut st = Obj::new(o.field("stickers")?, &stp)?;
    ability.eternal = st.bool("eternal")?;
    ability.perishable = st.bool("perishable")?;
    ability.perish_tally = st.opt_num("perish_tally")?.into();
    ability.rental = st.bool("rental")?;
    let pinned = st.bool("pinned")?;
    st.done()?;
    o.done()?;
    Ok(Card {
        sort_id,
        center,
        base,
        ability,
        edition,
        seal,
        debuff,
        facing,
        base_cost,
        extra_cost,
        cost,
        sell_cost,
        added_to_deck,
        pinned,
        lucky_trigger: false,
        vampired: false,
        shattered: false,
        destroyed: false,
        getting_sliced: false,
        juice: false,
        wheel_flipped: false,
        view_epoch: 0,
    })
}

fn cards_json<'a>(cards: impl IntoIterator<Item = &'a Card>) -> Value {
    Value::Array(cards.into_iter().map(card_json).collect())
}

fn cards_from(v: &[Value], path: &str) -> Result<Vec<Card>> {
    v.iter()
        .enumerate()
        .map(|(i, c)| card_from(c, &format!("{path}[{i}]")))
        .collect()
}

// ---------------------------------------------------------------------------
// GameState
// ---------------------------------------------------------------------------

/// Whether some rule reads this center's `used_jokers` mark: the Joker, Tarot, Planet, Spectral
/// and Voucher pools (common_events.lua:1987) and the Soul / Black Hole rolls (2090, 2096). Lua
/// marks every created center, playing cards' `c_base` and enhancements included; the snapshot
/// leaves out the marks nothing reads.
fn pool_read(key: &str) -> bool {
    jackdaw_data::center_by_key(key).is_some_and(|c| {
        matches!(
            c.get().set,
            CenterSet::Joker
                | CenterSet::Tarot
                | CenterSet::Planet
                | CenterSet::Spectral
                | CenterSet::Voucher
        )
    })
}

/// The snapshot's `blind` section.
fn blind_json(gs: &GameState) -> Value {
    gs.blind.as_ref().map_or(Value::Null, |b| {
        let mut eye: Vec<&str> = b.eye_hands.iter().map(|h| h.name()).collect();
        eye.sort_unstable();
        json!({
            "key": b.key.map_or("", BlindId::key),
            "chips": num(b.chips),
            "mult": num(b.mult),
            "dollars": num(b.dollars),
            "boss": b.boss,
            "disabled": b.disabled,
            "triggered": b.triggered,
            "prepped": b.prepped,
            "eye_hands": eye,
            "mouth_hand": b.mouth_hand.map(HandType::name),
            "discards_sub": opt_num(b.discards_sub),
            "hands_sub": opt_num(b.hands_sub),
        })
    })
}

/// The snapshot's `hands` section.
pub(crate) fn hands_json(gs: &GameState) -> Value {
    Value::Object(
        HandType::ALL
            .iter()
            .map(|&h| {
                let s = gs.hand(h);
                (
                    h.name().to_owned(),
                    json!({
                        "level": num(s.level),
                        "chips": num(s.chips),
                        "mult": num(s.mult),
                        "played": num(s.played),
                        "played_this_round": num(s.played_this_round),
                        "visible": s.visible,
                    }),
                )
            })
            .collect(),
    )
}

/// The bound on an imported snapshot's sort ids and `next_sort_id`. The areas index their cards
/// by sort id in a table as long as the largest (`Areas::by_sort`), so an imported id sizes that
/// table: without a bound, one huge id would ask for gigabytes and abort the process. A run
/// hands out one id per card it makes, far fewer than this.
const SORT_ID_LIMIT: u32 = 1 << 24;

/// A list of a snapshot's cards: an area, or `sim.pending_deck_bottom` (`None`).
type CardList = Option<AreaId>;

fn list_path(list: CardList) -> String {
    match list {
        Some(a) => format!("$.areas.{}", a.name()),
        None => "$.sim.pending_deck_bottom".to_owned(),
    }
}

/// The sort ids of a snapshot's cards: the list each was seen in, and the largest. Each card's
/// sort id must be its own (the areas index the cards by it), and below `next_sort_id`, which
/// the run hands to its next new card.
#[derive(Default)]
struct SortIds {
    seen: HashMap<u32, CardList>,
    max: Option<u32>,
}

impl SortIds {
    /// Add the sort ids of `cards` (the cards of `list`), failing on one already seen or one
    /// not below `SORT_ID_LIMIT`.
    fn add<'a>(&mut self, cards: impl IntoIterator<Item = &'a Card>, list: CardList) -> Result<()> {
        for c in cards {
            if c.sort_id >= SORT_ID_LIMIT {
                return err(format!(
                    "{}: sort id {} is not below {SORT_ID_LIMIT}",
                    list_path(list),
                    c.sort_id
                ));
            }
            if let Some(first) = self.seen.insert(c.sort_id, list) {
                return err(format!(
                    "{}: two cards with sort id {} (the other in {})",
                    list_path(list),
                    c.sort_id,
                    list_path(first)
                ));
            }
            self.max = self.max.max(Some(c.sort_id));
        }
        Ok(())
    }

    /// Check `sim.next_sort_id` against the cards added: above every sort id, and not above
    /// `SORT_ID_LIMIT`.
    fn check_next(&self, next_sort_id: u32) -> Result<()> {
        if next_sort_id > SORT_ID_LIMIT {
            return err(format!(
                "$.sim.next_sort_id: {next_sort_id} is above {SORT_ID_LIMIT}"
            ));
        }
        if let Some(max) = self.max
            && next_sort_id <= max
        {
            return err(format!(
                "$.sim.next_sort_id: {next_sort_id} is not above the largest sort id, {max}"
            ));
        }
        Ok(())
    }
}

/// The snapshot's `areas` section.
fn areas_json(gs: &GameState) -> Value {
    Value::Object(
        AreaId::ALL
            .iter()
            .map(|&a| (a.name().to_owned(), area_json(gs, a)))
            .collect(),
    )
}

/// One area's cards, as the snapshot writes them.
fn area_json(gs: &GameState, a: AreaId) -> Value {
    let mut cards = cards_json(gs.areas.get(a));
    // Deck and discard hold their cards face down; the snapshot writes them face up.
    if a.face_down() {
        for c in cards.as_array_mut().expect("array") {
            c["facing"] = json!("front");
        }
    }
    cards
}

/// The snapshot's `pack` section.
fn pack_json(gs: &GameState) -> Value {
    gs.pack.as_ref().map_or(Value::Null, |p| {
        json!({
            "kind": p.kind,
            "choices_remaining": num(p.choices_remaining),
            "dealt": dealt_held(gs),
            "return_phase": p.return_phase.name(),
        })
    })
}

/// The open pack's dealt cards still held (a consumable may have destroyed some), ascending:
/// its `dealt` as the snapshot holds it.
fn dealt_held(gs: &GameState) -> Vec<u32> {
    let Some(p) = gs.pack.as_ref() else {
        return Vec::new();
    };
    let mut held: Vec<u32> = p
        .dealt
        .iter()
        .copied()
        .filter(|&id| gs.areas.hand().iter().any(|c| c.sort_id == id))
        .collect();
    held.sort_unstable();
    held
}

/// The snapshot's `sim.last_score`.
pub(crate) fn last_score_json(gs: &GameState) -> Value {
    gs.sim.last_score.map_or(Value::Null, |s| {
        json!({
            "hand_type": s.hand_type.name(),
            "chips": num(s.chips),
            "mult": num(s.mult),
            "total": num(s.total),
            "dollars": num(s.dollars),
            "debuffed": s.debuffed,
        })
    })
}

/// A section of the snapshot that [`view`] reads and [`replace_views`] writes, by its name: a
/// top-level key of [`export`], an area (under `areas`) or `"last_score"` (under `sim`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    Schema,
    Phase,
    Run,
    Game,
    StartingParams,
    Modifiers,
    RoundResets,
    CurrentRound,
    RoundBonus,
    Blind,
    Hands,
    Tags,
    Sets,
    ConsumeableUsage,
    Areas,
    Area(AreaId),
    Pack,
    Rng,
    Sim,
    LastScore,
}

impl Section {
    fn from_name(name: &str) -> Option<Section> {
        if let Some(&a) = AreaId::ALL.iter().find(|a| a.name() == name) {
            return Some(Section::Area(a));
        }
        Some(match name {
            "schema" => Section::Schema,
            "phase" => Section::Phase,
            "run" => Section::Run,
            "game" => Section::Game,
            "starting_params" => Section::StartingParams,
            "modifiers" => Section::Modifiers,
            "round_resets" => Section::RoundResets,
            "current_round" => Section::CurrentRound,
            "round_bonus" => Section::RoundBonus,
            "blind" => Section::Blind,
            "hands" => Section::Hands,
            "tags" => Section::Tags,
            "sets" => Section::Sets,
            "consumeable_usage" => Section::ConsumeableUsage,
            "areas" => Section::Areas,
            "pack" => Section::Pack,
            "rng" => Section::Rng,
            "sim" => Section::Sim,
            "last_score" => Section::LastScore,
            _ => return None,
        })
    }

    /// Whether writing both would write some part twice: the same section, an area and
    /// `areas`, or `last_score` and `sim`.
    fn overlaps(self, other: Section) -> bool {
        self == other
            || matches!(
                (self, other),
                (Section::Areas, Section::Area(_))
                    | (Section::Area(_), Section::Areas)
                    | (Section::Sim, Section::LastScore)
                    | (Section::LastScore, Section::Sim)
            )
    }

    /// The section's JSON ([`view`]).
    fn json(self, gs: &GameState) -> Value {
        match self {
            Section::Schema => json!(SCHEMA),
            Section::Phase => json!(gs.phase.name()),
            Section::Run => run_json(gs),
            Section::Game => game_json(gs),
            Section::StartingParams => starting_params_json(gs),
            Section::Modifiers => modifiers_json(gs),
            Section::RoundResets => round_resets_json(gs),
            Section::CurrentRound => current_round_json(gs),
            Section::RoundBonus => round_bonus_json(gs),
            Section::Blind => blind_json(gs),
            Section::Hands => hands_json(gs),
            Section::Tags => json!(gs.tags.iter().map(|t| t.id.key()).collect::<Vec<_>>()),
            Section::Sets => sets_json(gs),
            Section::ConsumeableUsage => consumeable_usage_json(gs),
            Section::Areas => areas_json(gs),
            Section::Area(a) => area_json(gs, a),
            Section::Pack => pack_json(gs),
            Section::Rng => rng_json(gs),
            Section::Sim => sim_json(gs),
            Section::LastScore => last_score_json(gs),
        }
    }
}

/// One section of the snapshot, by name, without exporting the rest: a top-level key of
/// [`export`] (`"game"`, `"round_resets"`, `"current_round"`, `"sets"`, `"areas"`, `"sim"`, ...),
/// an area (`"hand"`, `"jokers"`, ...) or `"last_score"`. Each value is exactly the one
/// [`export`] holds there (under `areas` for an area, under `sim` for `last_score`), except
/// `"tags"`: the tags' keys, where the snapshot holds `{"key": ...}` objects. [`replace_views`]
/// writes them back.
pub fn view(gs: &GameState, name: &str) -> Option<Value> {
    Section::from_name(name).map(|s| s.json(gs))
}

/// A snapshot of the whole run.
pub fn export(gs: &GameState) -> Value {
    json!({
        "schema": SCHEMA,
        "phase": gs.phase.name(),
        "run": run_json(gs),
        "game": game_json(gs),
        "starting_params": starting_params_json(gs),
        "modifiers": modifiers_json(gs),
        "round_resets": round_resets_json(gs),
        "current_round": current_round_json(gs),
        "round_bonus": round_bonus_json(gs),
        "blind": blind_json(gs),
        "hands": hands_json(gs),
        "tags": gs.tags.iter().map(|t| json!({"key": t.id.key()})).collect::<Vec<_>>(),
        "sets": sets_json(gs),
        "consumeable_usage": consumeable_usage_json(gs),
        "areas": areas_json(gs),
        "pack": pack_json(gs),
        "rng": rng_json(gs),
        "sim": sim_json(gs),
    })
}

/// The snapshot's `run` section.
fn run_json(gs: &GameState) -> Value {
    json!({
        "seed": gs.rng.seed_str(),
        "back": gs.back.key(),
        "stake": num(gs.stake),
        "challenge": gs.challenge,
        "win_ante": num(gs.win_ante),
        "won": gs.won,
    })
}

/// The snapshot's `game` section.
fn game_json(gs: &GameState) -> Value {
    json!({
        "dollars": num(gs.dollars),
        "chips": num(gs.chips),
        "round": num(gs.round),
        "skips": num(gs.skips),
        "hands_played": num(gs.hands_played),
        "unused_discards": num(gs.unused_discards),
        "interest_cap": num(gs.interest_cap),
        "interest_amount": num(gs.interest_amount),
        "discount_percent": num(gs.discount_percent),
        "inflation": num(gs.inflation),
        "rental_rate": num(gs.rental_rate),
        "bankrupt_at": num(gs.bankrupt_at),
        "base_reroll_cost": num(gs.base_reroll_cost),
        "edition_rate": num(gs.edition_rate),
        "joker_rate": num(gs.joker_rate),
        "tarot_rate": num(gs.tarot_rate),
        "planet_rate": num(gs.planet_rate),
        "spectral_rate": num(gs.spectral_rate),
        "playing_card_rate": num(gs.playing_card_rate),
        "probabilities_normal": num(gs.probabilities_normal),
        "hand_size": num(gs.hand_size),
        "hand_sort": gs.hand_sort.name(),
        "joker_slots": num(gs.joker_slots),
        "consumable_slots": num(gs.consumable_slots),
        "starting_deck_size": num(gs.starting_deck_size),
        "last_tarot_planet": gs.last_tarot_planet.map(CenterId::key),
        "last_hand_played": gs.last_hand_played.map(HandType::name),
        "pack_size": num(gs.pack_size),
        "ecto_minus": num(gs.ecto_minus),
        "perishable_rounds": num(gs.perishable_rounds),
        "blind_on_deck": gs.blind_on_deck.map(BlindSlot::name),
        "shop_joker_max": num(gs.shop_joker_max),
        "first_shop_buffoon": gs.first_shop_buffoon,
        "orbital_choices": Value::Object(
            gs.orbital_choices
                .iter()
                .map(|(ante, hands)| {
                    let m: Map<String, Value> = BlindSlot::ALL
                        .iter()
                        .zip(hands)
                        .map(|(s, h)| (s.name().to_owned(), json!(h.name())))
                        .collect();
                    (ante.clone(), Value::Object(m))
                })
                .collect(),
        ),
    })
}

/// The snapshot's `starting_params` section.
fn starting_params_json(gs: &GameState) -> Value {
    let sp = &gs.starting_params;
    json!({
        "dollars": num(sp.dollars),
        "hand_size": num(sp.hand_size),
        "discards": num(sp.discards),
        "hands": num(sp.hands),
        "reroll_cost": num(sp.reroll_cost),
        "joker_slots": num(sp.joker_slots),
        "consumable_slots": num(sp.consumable_slots),
        "ante_scaling": num(sp.ante_scaling),
        "no_faces": sp.no_faces,
        "erratic_suits_and_ranks": sp.erratic_suits_and_ranks,
    })
}

/// The snapshot's `modifiers` section.
fn modifiers_json(gs: &GameState) -> Value {
    Value::Object(
        gs.modifiers
            .iter()
            .map(|(k, v)| (k.clone(), lua_value_json(v)))
            .collect(),
    )
}

/// The snapshot's `round_resets` section.
fn round_resets_json(gs: &GameState) -> Value {
    let rr = &gs.round_resets;
    let blind_states: Map<String, Value> = BlindSlot::ALL
        .iter()
        .map(|&s| (s.name().to_owned(), json!(rr.blind_state(s))))
        .collect();
    // Python stores Small/Big/Boss choices; Boss is absent until rolled.
    let mut choices = Map::new();
    for s in BlindSlot::ALL {
        if let Some(b) = rr.blind_choice(s) {
            choices.insert(s.name().to_owned(), json!(b.key()));
        }
    }
    let blind_tags = rr.blind_tags.map_or(Value::Null, |tags| {
        json!({
            "Small": tags[0].map(TagId::key),
            "Big": tags[1].map(TagId::key),
        })
    });
    json!({
        "hands": num(rr.hands),
        "discards": num(rr.discards),
        "reroll_cost": num(rr.reroll_cost),
        "temp_reroll_cost": opt_num(rr.temp_reroll_cost),
        "temp_handsize": opt_num(rr.temp_handsize),
        "ante": num(rr.ante),
        "blind_ante": num(rr.blind_ante),
        "blind_states": blind_states,
        "blind_choices": Value::Object(choices),
        "blind_tags": blind_tags,
        "boss_rerolled": rr.boss_rerolled,
    })
}

/// The snapshot's `current_round` section.
fn current_round_json(gs: &GameState) -> Value {
    let cr = &gs.current_round;
    json!({
        "hands_left": num(cr.hands_left),
        "hands_played": num(cr.hands_played),
        "discards_left": num(cr.discards_left),
        "discards_used": num(cr.discards_used),
        "reroll_cost": num(cr.reroll_cost),
        "reroll_cost_increase": num(cr.reroll_cost_increase),
        "free_rerolls": num(cr.free_rerolls),
        "jokers_purchased": num(cr.jokers_purchased),
        "voucher": cr.voucher.map(CenterId::key),
        "most_played_poker_hand": cr.most_played_poker_hand.name(),
        "idol_card": {"suit": cr.idol_card.0.name(), "rank": cr.idol_card.1.name(), "id": cr.idol_card.1.id()},
        "mail_card": {"rank": cr.mail_card.name(), "id": cr.mail_card.id()},
        "ancient_card": {"suit": cr.ancient_card.map(Suit::name)},
        "castle_card": {"suit": cr.castle_card.name()},
    })
}

/// The snapshot's `round_bonus` section.
fn round_bonus_json(gs: &GameState) -> Value {
    json!({"next_hands": num(gs.round_bonus.next_hands), "discards": num(gs.round_bonus.discards)})
}

/// The snapshot's `sets` section.
fn sets_json(gs: &GameState) -> Value {
    json!({
        "used_jokers": gs.sets.used_jokers.sorted_keys().into_iter().filter(|k| pool_read(k)).collect::<Vec<_>>(),
        "used_vouchers": gs.sets.used_vouchers.sorted_keys(),
        "banned_keys": gs.sets.banned_keys.iter().collect::<Vec<_>>(),
        "pool_flags": Value::Object(gs.sets.pool_flags.iter().map(|(k, v)| (k.clone(), lua_value_json(v))).collect()),
        "bosses_used": Value::Object(gs.sets.bosses_used.iter().map(|(b, v)| (b.key().to_owned(), num(v))).collect()),
    })
}

/// The snapshot's `consumeable_usage` section.
fn consumeable_usage_json(gs: &GameState) -> Value {
    let u = &gs.consumeable_usage;
    json!({
        "by_key": Value::Object(u.by_key.iter().map(|(k, v)| ((*k).to_owned(), num(*v))).collect()),
        "totals": Value::Object(u.totals.iter().map(|(k, v)| (k.clone(), num(*v))).collect()),
    })
}

/// The snapshot's `rng` section.
fn rng_json(gs: &GameState) -> Value {
    let streams: Map<String, Value> = gs
        .rng
        .streams()
        .map(|(k, v)| (k.to_owned(), num(v)))
        .collect();
    json!({
        "seed": gs.rng.seed_str(),
        "hashed_seed": num(gs.rng.hashed_seed()),
        "streams": streams,
    })
}

/// The snapshot's `sim` section.
fn sim_json(gs: &GameState) -> Value {
    let sim = &gs.sim;
    json!({
        "next_sort_id": sim.next_sort_id,
        "pending_tag_packs": sim.pending_tag_packs.iter().map(|c| c.key()).collect::<Vec<_>>(),
        "pending_deck_bottom": cards_json(&sim.pending_deck_bottom),
        "shop_d6ed": sim.shop_d6ed,
        "shop_free": sim.shop_free,
        "hand_last_poll_size": num(sim.hand_last_poll_size),
        "last_blind_was_boss": sim.last_blind_was_boss,
        "pending_cashout": num(sim.pending_cashout),
        "last_score": last_score_json(gs),
        "tag_history": sim.tag_history.iter().map(|t| t.key()).collect::<Vec<_>>(),
    })
}

fn str_list<'a>(v: &'a [Value], path: &str) -> Result<Vec<&'a str>> {
    v.iter()
        .map(|x| {
            x.as_str()
                .ok_or_else(|| SnapshotError(format!("{path}: expected strings")))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Import, a section at a time
// ---------------------------------------------------------------------------
//
// One reader per top-level section, which `import` and `replace_views` both use, so a section
// written back is checked as an import checks it. A reader checks what lies within its section;
// the checks across sections (the sort ids, the seed) are the callers'.

fn schema_from(v: &Value) -> Result<()> {
    match v.as_str() {
        Some(SCHEMA) => Ok(()),
        Some(other) => err(format!("unsupported schema {other:?}")),
        None => err("$.schema: expected a string"),
    }
}

fn phase_from(v: &Value) -> Result<Phase> {
    let name = v
        .as_str()
        .ok_or_else(|| SnapshotError("$.phase: expected a string".into()))?;
    phase(name, "$.phase")
}

/// The `run` section: the run's settings, and its seed (the RNG's, which `rng.seed` repeats).
struct RunSection {
    seed: String,
    back: CenterId,
    stake: f64,
    challenge: Option<String>,
    win_ante: f64,
    won: bool,
}

fn run_from(v: &Value) -> Result<RunSection> {
    let mut run = Obj::new(v, "$.run")?;
    let section = RunSection {
        seed: run.str("seed")?.to_owned(),
        back: center(run.str("back")?, "$.run.back")?,
        stake: run.num("stake")?,
        challenge: run.opt_str("challenge")?.map(str::to_owned),
        win_ante: run.num("win_ante")?,
        won: run.bool("won")?,
    };
    run.done()?;
    Ok(section)
}

/// The `game` section: [`GameState`]'s fields of the same names. The struct and its `write`
/// come from one list, so every field read is written.
macro_rules! game_section {
    ($($field:ident: $ty:ty),* $(,)?) => {
        struct GameSection {
            $($field: $ty,)*
        }

        impl GameSection {
            fn write(self, gs: &mut GameState) {
                $(gs.$field = self.$field;)*
            }
        }
    };
}

game_section! {
    dollars: f64,
    chips: f64,
    round: f64,
    skips: f64,
    hands_played: f64,
    unused_discards: f64,
    interest_cap: f64,
    interest_amount: f64,
    discount_percent: f64,
    inflation: f64,
    rental_rate: f64,
    bankrupt_at: f64,
    base_reroll_cost: f64,
    edition_rate: f64,
    joker_rate: f64,
    tarot_rate: f64,
    planet_rate: f64,
    spectral_rate: f64,
    playing_card_rate: f64,
    probabilities_normal: f64,
    hand_size: f64,
    hand_sort: HandSort,
    joker_slots: f64,
    consumable_slots: f64,
    starting_deck_size: f64,
    last_tarot_planet: Option<CenterId>,
    last_hand_played: Option<HandType>,
    pack_size: f64,
    ecto_minus: f64,
    perishable_rounds: f64,
    blind_on_deck: Option<BlindSlot>,
    shop_joker_max: f64,
    first_shop_buffoon: bool,
    orbital_choices: BTreeMap<String, [HandType; 3]>,
}

fn game_from(v: &Value) -> Result<GameSection> {
    let mut g = Obj::new(v, "$.game")?;
    let section = GameSection {
        dollars: g.num("dollars")?,
        chips: g.num("chips")?,
        round: g.num("round")?,
        skips: g.num("skips")?,
        hands_played: g.num("hands_played")?,
        unused_discards: g.num("unused_discards")?,
        interest_cap: g.num("interest_cap")?,
        interest_amount: g.num("interest_amount")?,
        discount_percent: g.num("discount_percent")?,
        inflation: g.num("inflation")?,
        rental_rate: g.num("rental_rate")?,
        bankrupt_at: g.num("bankrupt_at")?,
        base_reroll_cost: g.num("base_reroll_cost")?,
        edition_rate: g.num("edition_rate")?,
        joker_rate: g.num("joker_rate")?,
        tarot_rate: g.num("tarot_rate")?,
        planet_rate: g.num("planet_rate")?,
        spectral_rate: g.num("spectral_rate")?,
        playing_card_rate: g.num("playing_card_rate")?,
        probabilities_normal: g.num("probabilities_normal")?,
        hand_size: g.num("hand_size")?,
        hand_sort: {
            let m = g.str("hand_sort")?;
            HandSort::from_name(m)
                .ok_or_else(|| SnapshotError(format!("$.game.hand_sort: {m:?}")))?
        },
        joker_slots: g.num("joker_slots")?,
        consumable_slots: g.num("consumable_slots")?,
        starting_deck_size: g.num("starting_deck_size")?,
        last_tarot_planet: g
            .opt_str("last_tarot_planet")?
            .map(|k| center(k, "$.game.last_tarot_planet"))
            .transpose()?,
        last_hand_played: g
            .opt_str("last_hand_played")?
            .map(|h| hand_type(h, "$.game.last_hand_played"))
            .transpose()?,
        pack_size: g.num("pack_size")?,
        ecto_minus: g.num("ecto_minus")?,
        perishable_rounds: g.num("perishable_rounds")?,
        blind_on_deck: g
            .opt_str("blind_on_deck")?
            .map(|b| {
                BlindSlot::from_name(b)
                    .ok_or_else(|| SnapshotError(format!("$.game.blind_on_deck: {b:?}")))
            })
            .transpose()?,
        shop_joker_max: g.num("shop_joker_max")?,
        first_shop_buffoon: g.bool("first_shop_buffoon")?,
        orbital_choices: match g.field("orbital_choices")? {
            Value::Object(m) => m
                .iter()
                .map(|(ante, v)| {
                    let p = format!("$.game.orbital_choices.{ante}");
                    let mut o = Obj::new(v, &p)?;
                    let mut hands = [HandType::HighCard; 3];
                    for (i, slot) in BlindSlot::ALL.iter().enumerate() {
                        hands[i] = hand_type(o.str(slot.name())?, &p)?;
                    }
                    o.done()?;
                    Ok((ante.clone(), hands))
                })
                .collect::<Result<_>>()?,
            other => return err(format!("$.game.orbital_choices: {other}")),
        },
    };
    g.done()?;
    Ok(section)
}

fn starting_params_from(v: &Value) -> Result<StartingParams> {
    let mut sp = Obj::new(v, "$.starting_params")?;
    let starting_params = StartingParams {
        dollars: sp.num("dollars")?,
        hand_size: sp.num("hand_size")?,
        discards: sp.num("discards")?,
        hands: sp.num("hands")?,
        reroll_cost: sp.num("reroll_cost")?,
        joker_slots: sp.num("joker_slots")?,
        consumable_slots: sp.num("consumable_slots")?,
        ante_scaling: sp.num("ante_scaling")?,
        no_faces: sp.bool("no_faces")?,
        erratic_suits_and_ranks: sp.bool("erratic_suits_and_ranks")?,
    };
    sp.done()?;
    Ok(starting_params)
}

fn modifiers_from(v: &Value) -> Result<BTreeMap<String, LuaValue>> {
    match v {
        Value::Object(map) => map
            .iter()
            .map(|(k, v)| Ok((k.clone(), lua_value(v, &format!("$.modifiers.{k}"))?)))
            .collect(),
        other => err(format!("$.modifiers: expected an object, got {other}")),
    }
}

fn round_resets_from(v: &Value) -> Result<RoundResets> {
    let mut rr = Obj::new(v, "$.round_resets")?;
    let mut states = Obj::new(rr.field("blind_states")?, "$.round_resets.blind_states")?;
    let state = |s: &str| {
        RoundResets::STATES
            .into_iter()
            .find(|&n| n == s)
            .ok_or_else(|| {
                SnapshotError(format!("$.round_resets.blind_states: unknown state {s:?}"))
            })
    };
    let blind_states = [
        state(states.str("Small")?)?,
        state(states.str("Big")?)?,
        state(states.str("Boss")?)?,
    ];
    states.done()?;
    let mut choices = Obj::new(rr.field("blind_choices")?, "$.round_resets.blind_choices")?;
    let mut blind_choices = [None; 3];
    for (i, slot) in BlindSlot::ALL.iter().enumerate() {
        if let Some(k) = choices.opt_str(slot.name())? {
            blind_choices[i] = Some(blind(k, "$.round_resets.blind_choices")?);
        }
    }
    choices.done()?;
    let blind_tags = match rr.opt("blind_tags") {
        None => None,
        Some(bt) => {
            let mut t = Obj::new(bt, "$.round_resets.blind_tags")?;
            let small = t
                .opt_str("Small")?
                .map(|k| tag(k, "$.round_resets.blind_tags"))
                .transpose()?;
            let big = t
                .opt_str("Big")?
                .map(|k| tag(k, "$.round_resets.blind_tags"))
                .transpose()?;
            t.done()?;
            Some([small, big])
        }
    };
    let round_resets = RoundResets {
        hands: rr.num("hands")?,
        discards: rr.num("discards")?,
        reroll_cost: rr.num("reroll_cost")?,
        temp_reroll_cost: rr.opt_num("temp_reroll_cost")?,
        temp_handsize: rr.opt_num("temp_handsize")?,
        ante: rr.num("ante")?,
        blind_ante: rr.num("blind_ante")?,
        blind_states,
        blind_choices,
        blind_tags,
        boss_rerolled: rr.bool("boss_rerolled")?,
    };
    rr.done()?;
    Ok(round_resets)
}

fn current_round_from(v: &Value) -> Result<CurrentRound> {
    let mut cr = Obj::new(v, "$.current_round")?;
    let mut idol = Obj::new(cr.field("idol_card")?, "$.current_round.idol_card")?;
    let idol_card = (
        suit(idol.str("suit")?, "$.idol_card")?,
        rank(idol.str("rank")?, "$.idol_card")?,
    );
    idol.num("id")?;
    idol.done()?;
    let mut mail = Obj::new(cr.field("mail_card")?, "$.current_round.mail_card")?;
    let mail_card = rank(mail.str("rank")?, "$.mail_card")?;
    mail.num("id")?;
    mail.done()?;
    let mut anc = Obj::new(cr.field("ancient_card")?, "$.current_round.ancient_card")?;
    let ancient_card = anc
        .opt_str("suit")?
        .map(|s| suit(s, "$.ancient_card"))
        .transpose()?;
    anc.done()?;
    let mut castle = Obj::new(cr.field("castle_card")?, "$.current_round.castle_card")?;
    let castle_card = suit(castle.str("suit")?, "$.castle_card")?;
    castle.done()?;
    let current_round = CurrentRound {
        hands_left: cr.num("hands_left")?,
        hands_played: cr.num("hands_played")?,
        discards_left: cr.num("discards_left")?,
        discards_used: cr.num("discards_used")?,
        reroll_cost: cr.num("reroll_cost")?,
        reroll_cost_increase: cr.num("reroll_cost_increase")?,
        free_rerolls: cr.num("free_rerolls")?,
        jokers_purchased: cr.num("jokers_purchased")?,
        voucher: cr
            .opt_str("voucher")?
            .map(|k| center(k, "$.current_round.voucher"))
            .transpose()?,
        most_played_poker_hand: hand_type(cr.str("most_played_poker_hand")?, "$.current_round")?,
        idol_card,
        mail_card,
        ancient_card,
        castle_card,
    };
    cr.done()?;
    Ok(current_round)
}

fn round_bonus_from(v: &Value) -> Result<RoundBonus> {
    let mut rb = Obj::new(v, "$.round_bonus")?;
    let round_bonus = RoundBonus {
        next_hands: rb.num("next_hands")?,
        discards: rb.num("discards")?,
    };
    rb.done()?;
    Ok(round_bonus)
}

/// The `blind` section: `null` before the run's first blind.
fn blind_from(v: &Value) -> Result<Option<BlindState>> {
    if v.is_null() {
        return Ok(None);
    }
    let mut b = Obj::new(v, "$.blind")?;
    let key = b.str("key")?;
    let eye = str_list(b.arr("eye_hands")?, "$.blind.eye_hands")?
        .into_iter()
        .map(|h| hand_type(h, "$.blind.eye_hands"))
        .collect::<Result<Vec<_>>>()?;
    let st = BlindState {
        key: if key.is_empty() {
            None
        } else {
            Some(blind(key, "$.blind.key")?)
        },
        chips: b.num("chips")?,
        mult: b.num("mult")?,
        dollars: b.num("dollars")?,
        boss: b.bool("boss")?,
        disabled: b.bool("disabled")?,
        triggered: b.bool("triggered")?,
        prepped: b.bool("prepped")?,
        eye_hands: eye,
        mouth_hand: b
            .opt_str("mouth_hand")?
            .map(|h| hand_type(h, "$.blind.mouth_hand"))
            .transpose()?,
        discards_sub: b.opt_num("discards_sub")?,
        hands_sub: b.opt_num("hands_sub")?,
    };
    b.done()?;
    Ok(Some(st))
}

fn hands_from(v: &Value) -> Result<[HandState; 12]> {
    let mut hs = Obj::new(v, "$.hands")?;
    let mut hands = [HandState {
        level: 0.0,
        chips: 0.0,
        mult: 0.0,
        played: 0.0,
        played_this_round: 0.0,
        visible: false,
    }; 12];
    for h in HandType::ALL {
        let p = format!("$.hands.{}", h.name());
        let mut e = Obj::new(hs.field(h.name())?, &p)?;
        hands[h.index()] = HandState {
            level: e.num("level")?,
            chips: e.num("chips")?,
            mult: e.num("mult")?,
            played: e.num("played")?,
            played_this_round: e.num("played_this_round")?,
            visible: e.bool("visible")?,
        };
        e.done()?;
    }
    hs.done()?;
    Ok(hands)
}

/// The `tags` section as the snapshot holds it: `{"key": ...}` objects.
fn tags_from(v: &Value) -> Result<Vec<HeldTag>> {
    let Some(tags) = v.as_array() else {
        return err("$.tags: expected an array");
    };
    tags.iter()
        .map(|t| {
            let mut to = Obj::new(t, "$.tags[]")?;
            let k = tag(to.str("key")?, "$.tags[]")?;
            to.done()?;
            Ok(HeldTag::new(k))
        })
        .collect()
}

/// The tags as [`view`] gives them: their keys.
fn tag_keys_from(v: &Value) -> Result<Vec<HeldTag>> {
    let Some(keys) = v.as_array() else {
        return err("$.tags: expected an array");
    };
    str_list(keys, "$.tags")?
        .into_iter()
        .map(|k| Ok(HeldTag::new(tag(k, "$.tags[]")?)))
        .collect()
}

fn sets_from(v: &Value) -> Result<Sets> {
    let mut sets_o = Obj::new(v, "$.sets")?;
    let center_keys = |v: &[Value], path: &str| -> Result<CenterBits> {
        str_list(v, path)?
            .into_iter()
            .map(|k| center(k, path))
            .collect()
    };
    let sets = Sets {
        used_jokers: center_keys(sets_o.arr("used_jokers")?, "$.sets.used_jokers")?,
        used_vouchers: center_keys(sets_o.arr("used_vouchers")?, "$.sets.used_vouchers")?,
        banned_keys: str_list(sets_o.arr("banned_keys")?, "$.sets.banned_keys")?
            .into_iter()
            .map(str::to_owned)
            .collect(),
        pool_flags: match sets_o.field("pool_flags")? {
            Value::Object(m) => m
                .iter()
                .map(|(k, v)| Ok((k.clone(), lua_value(v, "$.sets.pool_flags")?)))
                .collect::<Result<_>>()?,
            other => return err(format!("$.sets.pool_flags: {other}")),
        },
        bosses_used: match sets_o.field("bosses_used")? {
            Value::Object(m) => {
                let mut counts = BossCounts::empty();
                for (k, v) in m {
                    counts.set(
                        blind(k, "$.sets.bosses_used")?,
                        as_num(v, "$.sets.bosses_used")?,
                    );
                }
                counts
            }
            other => return err(format!("$.sets.bosses_used: {other}")),
        },
    };
    sets_o.done()?;
    Ok(sets)
}

fn consumeable_usage_from(v: &Value) -> Result<ConsumeableUsage> {
    let mut cu = Obj::new(v, "$.consumeable_usage")?;
    let consumeable_usage = ConsumeableUsage {
        by_key: match cu.field("by_key")? {
            Value::Object(m) => m
                .iter()
                .map(|(k, v)| {
                    Ok((
                        center(k, "$.consumeable_usage")?.key(),
                        as_num(v, "$.consumeable_usage")?,
                    ))
                })
                .collect::<Result<_>>()?,
            other => return err(format!("$.consumeable_usage.by_key: {other}")),
        },
        totals: match cu.field("totals")? {
            Value::Object(m) => m
                .iter()
                .map(|(k, v)| Ok((k.clone(), as_num(v, "$.consumeable_usage.totals")?)))
                .collect::<Result<_>>()?,
            other => return err(format!("$.consumeable_usage.totals: {other}")),
        },
    };
    cu.done()?;
    Ok(consumeable_usage)
}

/// One area's cards. The deck and the discard pile hold theirs face down; the snapshot writes
/// them face up.
fn area_from(v: &Value, a: AreaId) -> Result<Vec<Card>> {
    let p = format!("$.areas.{}", a.name());
    let Some(list) = v.as_array() else {
        return err(format!("{p}: expected an array"));
    };
    let mut cards = cards_from(list, &p)?;
    if a.face_down() {
        for c in &mut cards {
            c.facing = Facing::Back;
        }
    }
    Ok(cards)
}

/// The `areas` section: every area's cards, in area order.
fn areas_from(v: &Value) -> Result<Vec<(AreaId, Vec<Card>)>> {
    let mut ao = Obj::new(v, "$.areas")?;
    let areas = AreaId::ALL
        .into_iter()
        .map(|a| Ok((a, area_from(ao.field(a.name())?, a)?)))
        .collect::<Result<Vec<_>>>()?;
    ao.done()?;
    Ok(areas)
}

/// The `pack` section: `null` with no pack open.
fn pack_from(v: &Value) -> Result<Option<PackState>> {
    if v.is_null() {
        return Ok(None);
    }
    let mut p = Obj::new(v, "$.pack")?;
    let st = PackState {
        kind: p.str("kind")?.to_owned(),
        choices_remaining: p.num("choices_remaining")?,
        dealt: p
            .arr("dealt")?
            .iter()
            .map(|v| as_num(v, "$.pack.dealt").map(|x| x as u32))
            .collect::<Result<_>>()?,
        return_phase: phase(p.str("return_phase")?, "$.pack.return_phase")?,
    };
    p.done()?;
    Ok(Some(st))
}

/// The `rng` section: the seed (the run's, which `run.seed` repeats) and the streams.
struct RngSection {
    seed: String,
    hashed_seed: f64,
    streams: HashMap<String, f64>,
}

fn rng_from(v: &Value) -> Result<RngSection> {
    let mut r = Obj::new(v, "$.rng")?;
    let section = RngSection {
        seed: r.str("seed")?.to_owned(),
        hashed_seed: r.num("hashed_seed")?,
        streams: match r.field("streams")? {
            Value::Object(m) => m
                .iter()
                .map(|(k, v)| Ok((k.clone(), as_num(v, "$.rng.streams")?)))
                .collect::<Result<_>>()?,
            other => return err(format!("$.rng.streams: {other}")),
        },
    };
    r.done()?;
    Ok(section)
}

/// `sim.last_score`: `null` before the run's first hand.
fn last_score_from(v: &Value) -> Result<Option<LastScore>> {
    if v.is_null() {
        return Ok(None);
    }
    let mut l = Obj::new(v, "$.sim.last_score")?;
    let ls = LastScore {
        hand_type: hand_type(l.str("hand_type")?, "$.sim.last_score")?,
        chips: l.num("chips")?,
        mult: l.num("mult")?,
        total: l.num("total")?,
        dollars: l.num("dollars")?,
        debuffed: l.bool("debuffed")?,
    };
    l.done()?;
    Ok(Some(ls))
}

fn sim_from(v: &Value) -> Result<SimState> {
    let mut s = Obj::new(v, "$.sim")?;
    let last_score = last_score_from(s.opt("last_score").unwrap_or(&Value::Null))?;
    let sim = SimState {
        next_sort_id: s.num("next_sort_id")? as u32,
        pending_tag_packs: str_list(s.arr("pending_tag_packs")?, "$.sim.pending_tag_packs")?
            .into_iter()
            .map(|k| center(k, "$.sim.pending_tag_packs"))
            .collect::<Result<_>>()?,
        pending_deck_bottom: cards_from(
            s.arr("pending_deck_bottom")?,
            "$.sim.pending_deck_bottom",
        )?,
        shop_d6ed: s.bool("shop_d6ed")?,
        shop_free: s.bool("shop_free")?,
        hand_last_poll_size: s.num("hand_last_poll_size")?,
        last_blind_was_boss: s.bool("last_blind_was_boss")?,
        pending_cashout: s.num("pending_cashout")?,
        last_score,
        tag_history: str_list(s.arr("tag_history")?, "$.sim.tag_history")?
            .into_iter()
            .map(|k| tag(k, "$.sim.tag_history"))
            .collect::<Result<_>>()?,
    };
    s.done()?;
    Ok(sim)
}

/// A run from a snapshot.
pub fn import(v: &Value) -> Result<GameState> {
    let mut o = Obj::new(v, "$")?;
    schema_from(o.field("schema")?)?;
    let ph = phase_from(o.field("phase")?)?;
    let run = run_from(o.field("run")?)?;
    let game = game_from(o.field("game")?)?;
    let starting_params = starting_params_from(o.field("starting_params")?)?;
    let modifiers = modifiers_from(o.field("modifiers")?)?;
    let round_resets = round_resets_from(o.field("round_resets")?)?;
    let current_round = current_round_from(o.field("current_round")?)?;
    let round_bonus = round_bonus_from(o.field("round_bonus")?)?;
    let blind_state = blind_from(o.opt("blind").unwrap_or(&Value::Null))?;
    let hands = hands_from(o.field("hands")?)?;
    let tags = tags_from(o.field("tags")?)?;
    let sets = sets_from(o.field("sets")?)?;
    let consumeable_usage = consumeable_usage_from(o.field("consumeable_usage")?)?;
    let area_cards = areas_from(o.field("areas")?)?;
    let pack = pack_from(o.opt("pack").unwrap_or(&Value::Null))?;
    let rng = rng_from(o.field("rng")?)?;
    if rng.seed != run.seed {
        return err("$.rng.seed differs from $.run.seed");
    }
    let sim = sim_from(o.field("sim")?)?;
    o.done()?;

    let mut sort_ids = SortIds::default();
    for (a, cards) in &area_cards {
        sort_ids.add(cards, Some(*a))?;
    }
    sort_ids.add(&sim.pending_deck_bottom, None)?;
    sort_ids.check_next(sim.next_sort_id)?;
    // Only now that the sort ids are checked: the areas index their cards by them.
    let mut areas = Areas::default();
    for (a, cards) in area_cards {
        areas.set(a, cards);
    }

    let mut gs = GameState {
        phase: ph,
        back: run.back,
        stake: run.stake,
        challenge: run.challenge,
        win_ante: run.win_ante,
        won: run.won,
        dollars: game.dollars,
        chips: game.chips,
        round: game.round,
        skips: game.skips,
        hands_played: game.hands_played,
        unused_discards: game.unused_discards,
        interest_cap: game.interest_cap,
        interest_amount: game.interest_amount,
        discount_percent: game.discount_percent,
        inflation: game.inflation,
        rental_rate: game.rental_rate,
        bankrupt_at: game.bankrupt_at,
        base_reroll_cost: game.base_reroll_cost,
        edition_rate: game.edition_rate,
        joker_rate: game.joker_rate,
        tarot_rate: game.tarot_rate,
        planet_rate: game.planet_rate,
        spectral_rate: game.spectral_rate,
        playing_card_rate: game.playing_card_rate,
        probabilities_normal: game.probabilities_normal,
        hand_size: game.hand_size,
        hand_sort: game.hand_sort,
        joker_slots: game.joker_slots,
        consumable_slots: game.consumable_slots,
        starting_deck_size: game.starting_deck_size,
        last_tarot_planet: game.last_tarot_planet,
        last_hand_played: game.last_hand_played,
        pack_size: game.pack_size,
        ecto_minus: game.ecto_minus,
        perishable_rounds: game.perishable_rounds,
        blind_on_deck: game.blind_on_deck,
        shop_joker_max: game.shop_joker_max,
        first_shop_buffoon: game.first_shop_buffoon,
        orbital_choices: game.orbital_choices,
        starting_params,
        modifiers,
        round_resets,
        current_round,
        round_bonus,
        blind: blind_state,
        hands,
        tags,
        sets,
        consumeable_usage,
        areas,
        pack,
        rng: Rng::from_parts(rng.seed, rng.hashed_seed, rng.streams),
        sim,
    };
    infer_wheel_flipped(&mut gs, true, true);
    Ok(gs)
}

// ---------------------------------------------------------------------------
// Writing sections back
// ---------------------------------------------------------------------------

/// `replace_state` and `replace_views` keep the run at its decision point: the snapshot's
/// phase must be the run's.
pub(crate) fn same_phase(snapshot: Phase, run: Phase) -> Result<()> {
    if snapshot == run {
        Ok(())
    } else {
        err(format!(
            "$.phase: the snapshot is at {}, the run at {}",
            snapshot.name(),
            run.name()
        ))
    }
}

/// The sections [`replace_views`] writes, read and checked one by one.
#[derive(Default)]
struct Sections {
    run: Option<RunSection>,
    game: Option<GameSection>,
    starting_params: Option<StartingParams>,
    modifiers: Option<BTreeMap<String, LuaValue>>,
    round_resets: Option<RoundResets>,
    current_round: Option<CurrentRound>,
    round_bonus: Option<RoundBonus>,
    blind: Option<Option<BlindState>>,
    hands: Option<[HandState; 12]>,
    tags: Option<Vec<HeldTag>>,
    sets: Option<Sets>,
    consumeable_usage: Option<ConsumeableUsage>,
    /// By area, in area order.
    areas: [Option<Vec<Card>>; 10],
    pack: Option<Option<PackState>>,
    rng: Option<RngSection>,
    sim: Option<SimState>,
    last_score: Option<Option<LastScore>>,
}

impl Sections {
    /// Read `v` as the section, checking what lies within it.
    fn read(&mut self, section: Section, v: &Value, run_phase: Phase) -> Result<()> {
        match section {
            Section::Schema => schema_from(v)?,
            Section::Phase => same_phase(phase_from(v)?, run_phase)?,
            Section::Run => self.run = Some(run_from(v)?),
            Section::Game => self.game = Some(game_from(v)?),
            Section::StartingParams => self.starting_params = Some(starting_params_from(v)?),
            Section::Modifiers => self.modifiers = Some(modifiers_from(v)?),
            Section::RoundResets => self.round_resets = Some(round_resets_from(v)?),
            Section::CurrentRound => self.current_round = Some(current_round_from(v)?),
            Section::RoundBonus => self.round_bonus = Some(round_bonus_from(v)?),
            Section::Blind => self.blind = Some(blind_from(v)?),
            Section::Hands => self.hands = Some(hands_from(v)?),
            Section::Tags => self.tags = Some(tag_keys_from(v)?),
            Section::Sets => self.sets = Some(sets_from(v)?),
            Section::ConsumeableUsage => {
                self.consumeable_usage = Some(consumeable_usage_from(v)?);
            }
            Section::Areas => {
                for (a, cards) in areas_from(v)? {
                    self.areas[a as usize] = Some(cards);
                }
            }
            Section::Area(a) => self.areas[a as usize] = Some(area_from(v, a)?),
            Section::Pack => self.pack = Some(pack_from(v)?),
            Section::Rng => self.rng = Some(rng_from(v)?),
            Section::Sim => self.sim = Some(sim_from(v)?),
            Section::LastScore => self.last_score = Some(last_score_from(v)?),
        }
        Ok(())
    }

    /// The import's checks across sections, on the state the sections make with the rest of
    /// `gs`: `run` and `rng` hold one seed, and the sort ids (when cards are written).
    fn check(&self, gs: &GameState) -> Result<()> {
        let run_seed = self.run.as_ref().map(|r| r.seed.as_str());
        let rng_seed = self.rng.as_ref().map(|r| r.seed.as_str());
        if run_seed.unwrap_or(gs.rng.seed_str()) != rng_seed.unwrap_or(gs.rng.seed_str()) {
            return err("$.rng.seed differs from $.run.seed");
        }
        if self.sim.is_some() || self.areas.iter().any(Option::is_some) {
            let mut sort_ids = SortIds::default();
            for (a, cards) in AreaId::ALL.into_iter().zip(&self.areas) {
                match cards {
                    Some(cards) => sort_ids.add(cards, Some(a))?,
                    None => sort_ids.add(gs.areas.get(a), Some(a))?,
                }
            }
            let sim = self.sim.as_ref().unwrap_or(&gs.sim);
            sort_ids.add(&sim.pending_deck_bottom, None)?;
            sort_ids.check_next(sim.next_sort_id)?;
        }
        Ok(())
    }

    /// Put the (checked) sections into `gs`.
    fn write(self, gs: &mut GameState) {
        let Sections {
            run,
            game,
            starting_params,
            modifiers,
            round_resets,
            current_round,
            round_bonus,
            blind,
            hands,
            tags,
            sets,
            consumeable_usage,
            areas,
            pack,
            rng,
            sim,
            last_score,
        } = self;
        let new_hand = areas[AreaId::Hand as usize].is_some();
        let new_discard = areas[AreaId::Discard as usize].is_some();
        // The snapshot's `pack.dealt` lists the dealt cards the hand holds: with a new hand, the
        // pack keeps those the old hand held, as the import of the edited snapshot does.
        if new_hand && pack.is_none() {
            let held = dealt_held(gs);
            if let Some(p) = gs.pack.as_mut() {
                p.dealt = held;
            }
        }
        // Empty the areas written before filling any: a card moves from one to another.
        for (a, cards) in AreaId::ALL.into_iter().zip(&areas) {
            if cards.is_some() {
                gs.areas.clear(a);
            }
        }
        for (a, cards) in AreaId::ALL.into_iter().zip(areas) {
            if let Some(cards) = cards {
                gs.areas.set(a, cards);
            }
        }
        if let Some(r) = run {
            // The seed is the RNG's, which `check` found the same.
            gs.back = r.back;
            gs.stake = r.stake;
            gs.challenge = r.challenge;
            gs.win_ante = r.win_ante;
            gs.won = r.won;
        }
        if let Some(g) = game {
            g.write(gs);
        }
        if let Some(x) = starting_params {
            gs.starting_params = x;
        }
        if let Some(x) = modifiers {
            gs.modifiers = x;
        }
        if let Some(x) = round_resets {
            gs.round_resets = x;
        }
        if let Some(x) = current_round {
            gs.current_round = x;
        }
        if let Some(x) = round_bonus {
            gs.round_bonus = x;
        }
        if let Some(x) = blind {
            gs.blind = x;
        }
        if let Some(x) = hands {
            gs.hands = x;
        }
        if let Some(x) = tags {
            gs.tags = x;
        }
        if let Some(x) = sets {
            gs.sets = x;
        }
        if let Some(x) = consumeable_usage {
            gs.consumeable_usage = x;
        }
        if let Some(x) = pack {
            gs.pack = x;
        }
        if let Some(r) = rng {
            // The roll bound is the run's mode, not the snapshot's.
            let bound = gs.rng.bound();
            gs.rng = Rng::from_parts(r.seed, r.hashed_seed, r.streams);
            gs.rng.set_bound(bound);
        }
        if let Some(x) = sim {
            gs.sim = x;
        }
        if let Some(x) = last_score {
            gs.sim.last_score = x;
        }
        infer_wheel_flipped(gs, new_hand, new_discard);
    }
}

/// Write sections of the snapshot back into `gs`, keeping the rest: each named as [`view`]
/// names it (a top-level key of [`export`], an area or `"last_score"`) and given as [`view`]
/// gives it (`"tags"` as the tags' keys). The state is what [`import`] gives for [`export`]
/// with those sections replaced, after the same checks (each section's values, the sort ids
/// across the areas and `sim.pending_deck_bottom`, `sim.next_sort_id`, the seed `run` and
/// `rng` share), and the sections not written keep what a snapshot doesn't hold, which an
/// import starts over (a card's [`Card::view_epoch`] and shake, the RNG's roll bound). The
/// phase must stay the run's and the schema this one, and two names that write the same part
/// (an area and `"areas"`, `"last_score"` and `"sim"`) are refused. On an error `gs` is
/// unchanged.
pub fn replace_views(gs: &mut GameState, views: &[(&str, &Value)]) -> Result<()> {
    let mut sections = Sections::default();
    let mut given: Vec<(Section, &str)> = Vec::with_capacity(views.len());
    for &(name, v) in views {
        let Some(section) = Section::from_name(name) else {
            return err(format!("unknown view {name:?}"));
        };
        if let Some(&(_, first)) = given.iter().find(|(s, _)| s.overlaps(section)) {
            return err(if first == name {
                format!("view {name:?} given twice")
            } else {
                format!("views {first:?} and {name:?} overlap")
            });
        }
        given.push((section, name));
        sections.read(section, v, gs.phase)?;
    }
    sections.check(gs)?;
    sections.write(gs);
    Ok(())
}

/// A snapshot doesn't hold `wheel_flipped` ([`Card::wheel_flipped`]), so an import makes it up
/// for the hand (`hand`) and the discard pile (`discard`) it reads, never showing more in the
/// deck view than the game would: the hand's face-down cards were dealt face down, and in a
/// round whose boss deals face down and hasn't been disabled (blind.lua:370-372), or under the
/// `flipped_cards` challenge rule, so may any card of the discard pile have been.
fn infer_wheel_flipped(gs: &mut GameState, hand: bool, discard: bool) {
    use jackdaw_data::blinds::{BL_FISH, BL_HOUSE, BL_MARK, BL_WHEEL};
    if hand {
        gs.areas.get_mut(AreaId::Hand).for_each(|c| {
            if c.facing == Facing::Back {
                c.wheel_flipped = true;
            }
        });
    }
    if !discard {
        return;
    }
    let boss = gs.blind.as_ref().is_some_and(|b| {
        !b.disabled
            && b.key
                .is_some_and(|k| [BL_WHEEL, BL_HOUSE, BL_MARK, BL_FISH].contains(&k))
    });
    if boss || gs.modifiers.contains_key("flipped_cards") {
        gs.areas
            .get_mut(AreaId::Discard)
            .for_each(|c| c.wheel_flipped = true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_round_trip() {
        for x in [0.0, 1.0, 1.5, -2.0, 1e300, f64::INFINITY, f64::NEG_INFINITY] {
            let back = as_num(&num(x), "$").unwrap();
            assert_eq!(back.to_bits(), x.to_bits(), "{x}");
        }
        assert!(as_num(&num(f64::NAN), "$").unwrap().is_nan());
        // The canonical form has one zero.
        assert_eq!(num(-0.0), json!(0));
        assert_eq!(num(3.0), json!(3));
        assert_eq!(num(0.25), json!(0.25));
    }

    /// A new run's snapshot, with a card moved from the deck to the hand.
    fn run_snapshot() -> Value {
        let spec = crate::run::RunSpec {
            back: crate::card::center_by_key("b_red").unwrap(),
            stake: 1,
            seed: "SORTIDS".to_owned(),
            challenge: None,
        };
        let mut v = crate::game::Game::new_run(&spec).unwrap().snapshot();
        let card = v["areas"]["deck"].as_array_mut().unwrap().pop().unwrap();
        v["areas"]["hand"].as_array_mut().unwrap().push(card);
        v
    }

    fn sort_id(v: &Value, area: &str, i: usize) -> Value {
        v["areas"][area][i]["sort_id"].clone()
    }

    #[test]
    fn views_are_the_snapshots_sections() {
        let gs = import(&run_snapshot()).unwrap();
        let v = export(&gs);
        for (key, section) in v.as_object().unwrap() {
            let want = if key == "tags" {
                // The tags' keys, not the snapshot's `{"key": ...}` objects.
                json!(
                    section
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| t["key"].clone())
                        .collect::<Vec<_>>()
                )
            } else {
                section.clone()
            };
            assert_eq!(view(&gs, key).as_ref(), Some(&want), "{key}");
        }
        for a in AreaId::ALL {
            assert_eq!(view(&gs, a.name()).unwrap(), v["areas"][a.name()], "{a:?}");
        }
        assert_eq!(view(&gs, "last_score").unwrap(), v["sim"]["last_score"]);
        assert_eq!(view(&gs, "nope"), None);
    }

    #[test]
    fn a_run_imports() {
        let v = run_snapshot();
        assert_eq!(export(&import(&v).unwrap()), v);
    }

    #[test]
    fn sort_ids_must_differ() {
        // In one area.
        let mut v = run_snapshot();
        v["areas"]["deck"][1]["sort_id"] = sort_id(&v, "deck", 0);
        let e = import(&v).unwrap_err().0;
        assert!(e.starts_with("$.areas.deck: two cards with sort id"), "{e}");
        // Across areas.
        let mut v = run_snapshot();
        v["areas"]["hand"][0]["sort_id"] = sort_id(&v, "deck", 3);
        let e = import(&v).unwrap_err().0;
        assert!(e.contains("(the other in $.areas.deck)"), "{e}");
        // With a pending stone card.
        let mut v = run_snapshot();
        let mut card = v["areas"]["hand"][0].clone();
        card["sort_id"] = sort_id(&v, "deck", 5);
        v["sim"]["pending_deck_bottom"] = json!([card]);
        let e = import(&v).unwrap_err().0;
        assert!(e.starts_with("$.sim.pending_deck_bottom: two cards"), "{e}");
    }

    #[test]
    fn next_sort_id_must_be_above_every_sort_id() {
        let mut v = run_snapshot();
        let max = AreaId::ALL
            .iter()
            .flat_map(|a| v["areas"][a.name()].as_array().unwrap())
            .map(|c| c["sort_id"].as_u64().unwrap())
            .max()
            .unwrap();
        assert!(v["sim"]["next_sort_id"].as_u64().unwrap() > max);
        v["sim"]["next_sort_id"] = json!(max + 1);
        assert!(import(&v).is_ok());
        v["sim"]["next_sort_id"] = json!(max);
        let e = import(&v).unwrap_err().0;
        assert!(e.starts_with("$.sim.next_sort_id:"), "{e}");
    }

    #[test]
    fn sort_ids_are_bounded() {
        // A huge sort id is refused before the areas index it, instead of sizing their table
        // (4e9 ids would be 16 GiB).
        let mut v = run_snapshot();
        v["areas"]["deck"][0]["sort_id"] = json!(4_000_000_000u64);
        v["sim"]["next_sort_id"] = json!(4_000_000_001u64);
        let e = import(&v).unwrap_err().0;
        assert!(
            e.starts_with("$.areas.deck: sort id 4000000000 is not below"),
            "{e}"
        );
        // So is a huge next_sort_id, which the run would hand to its next new card.
        let mut v = run_snapshot();
        v["sim"]["next_sort_id"] = json!(u64::from(SORT_ID_LIMIT) + 1);
        let e = import(&v).unwrap_err().0;
        assert!(e.starts_with("$.sim.next_sort_id:"), "{e}");
        // Up to the bound, both import.
        let mut v = run_snapshot();
        v["areas"]["deck"][0]["sort_id"] = json!(SORT_ID_LIMIT - 1);
        v["sim"]["next_sort_id"] = json!(SORT_ID_LIMIT);
        assert!(import(&v).is_ok());
    }

    /// `replace_views` with `edit` on views, and `import` of the snapshot so edited (`put`
    /// writes a view into the snapshot): the same result, or the same error and `gs` unchanged.
    fn write_back(
        gs: &mut GameState,
        views: &[(&str, Value)],
        put: impl FnOnce(&mut Value),
    ) -> Result<()> {
        let before = export(gs);
        let mut snap = before.clone();
        put(&mut snap);
        let refs: Vec<(&str, &Value)> = views.iter().map(|(n, v)| (*n, v)).collect();
        let got = replace_views(gs, &refs);
        match (&got, import(&snap)) {
            (Ok(()), Ok(want)) => assert_eq!(export(gs), export(&want)),
            (Err(e), Err(want)) => {
                assert_eq!(e, &want);
                assert_eq!(export(gs), before, "refused, unchanged");
            }
            (got, want) => panic!("replace_views {got:?}, import {want:?}"),
        }
        got
    }

    #[test]
    fn views_write_back() {
        let mut gs = import(&run_snapshot()).unwrap();
        let v = export(&gs);
        // Each section as it is.
        let mut names: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        names.extend(AreaId::ALL.iter().map(|a| a.name()));
        names.push("last_score");
        for name in names {
            let section = view(&gs, name).unwrap();
            replace_views(&mut gs, &[(name, &section)]).unwrap();
            assert_eq!(export(&gs), v, "{name}");
        }
        // A section edited: the hand levels after a Planet.
        let mut hands = view(&gs, "hands").unwrap();
        hands["Flush"]["level"] = json!(3);
        hands["Flush"]["chips"] = json!(65);
        write_back(&mut gs, &[("hands", hands.clone())], |s| s["hands"] = hands).unwrap();
        assert_eq!(gs.hand(HandType::Flush).level, 3.0);
        // The tags as the view gives them: their keys.
        let tags = json!(["tag_double", "tag_economy"]);
        write_back(&mut gs, &[("tags", tags)], |s| {
            s["tags"] = json!([{"key": "tag_double"}, {"key": "tag_economy"}]);
        })
        .unwrap();
        assert_eq!(
            view(&gs, "tags").unwrap(),
            json!(["tag_double", "tag_economy"])
        );
        let e = write_back(&mut gs, &[("tags", json!(["tag_nope"]))], |s| {
            s["tags"] = json!([{"key": "tag_nope"}]);
        })
        .unwrap_err();
        assert_eq!(e.0, "$.tags[]: unknown tag \"tag_nope\"");
        let e = replace_views(&mut gs, &[("tags", &json!([{"key": "tag_double"}]))]);
        assert_eq!(e.unwrap_err().0, "$.tags: expected strings");
    }

    #[test]
    fn views_move_cards_together() {
        let mut gs = import(&run_snapshot()).unwrap();
        let (mut hand, mut deck) = (view(&gs, "hand").unwrap(), view(&gs, "deck").unwrap());
        let card = deck.as_array_mut().unwrap().pop().unwrap();
        hand.as_array_mut().unwrap().push(card.clone());
        // The hand alone would hold a card the deck still holds.
        let e = write_back(&mut gs, &[("hand", hand.clone())], |s| {
            s["areas"]["hand"] = hand.clone();
        })
        .unwrap_err();
        assert!(
            e.0.starts_with("$.areas.hand: two cards with sort id"),
            "{e}"
        );
        // With the deck, the card moves: face up in the hand.
        let views = [("deck", deck.clone()), ("hand", hand.clone())];
        write_back(&mut gs, &views, |s| {
            s["areas"]["deck"] = deck;
            s["areas"]["hand"] = hand;
        })
        .unwrap();
        let moved = gs.areas.hand().last().unwrap();
        assert_eq!(json!(moved.sort_id), card["sort_id"]);
        assert_eq!(moved.facing, Facing::Front);
        // Back to the deck, which holds its cards face down.
        let (mut hand, mut deck) = (view(&gs, "hand").unwrap(), view(&gs, "deck").unwrap());
        let card = hand.as_array_mut().unwrap().pop().unwrap();
        deck.as_array_mut().unwrap().push(card);
        let views = [("hand", hand), ("deck", deck)];
        write_back(&mut gs, &views, |s| {
            s["areas"]["hand"] = views[0].1.clone();
            s["areas"]["deck"] = views[1].1.clone();
        })
        .unwrap();
        assert_eq!(gs.areas.deck().last().unwrap().facing, Facing::Back);
    }

    #[test]
    fn views_are_checked_as_an_import() {
        let mut gs = import(&run_snapshot()).unwrap();
        // A new card's sort id must be below `next_sort_id`, unless `sim` hands out the next.
        let mut jokers = view(&gs, "jokers").unwrap();
        let mut card = view(&gs, "deck").unwrap()[0].clone();
        let mut sim = view(&gs, "sim").unwrap();
        let next = sim["next_sort_id"].as_u64().unwrap();
        card["sort_id"] = json!(next);
        jokers.as_array_mut().unwrap().push(card);
        let e = write_back(&mut gs, &[("jokers", jokers.clone())], |s| {
            s["areas"]["jokers"] = jokers.clone();
        })
        .unwrap_err();
        assert!(e.0.starts_with("$.sim.next_sort_id:"), "{e}");
        sim["next_sort_id"] = json!(next + 1);
        let views = [("jokers", jokers.clone()), ("sim", sim.clone())];
        write_back(&mut gs, &views, |s| {
            s["areas"]["jokers"] = jokers;
            s["sim"] = sim;
        })
        .unwrap();
        // `run` and `rng` hold one seed.
        let mut run = view(&gs, "run").unwrap();
        run["seed"] = json!("OTHER");
        let e =
            write_back(&mut gs, &[("run", run.clone())], |s| s["run"] = run.clone()).unwrap_err();
        assert_eq!(e.0, "$.rng.seed differs from $.run.seed");
        let mut rng = view(&gs, "rng").unwrap();
        rng["seed"] = json!("OTHER");
        let views = [("run", run.clone()), ("rng", rng.clone())];
        write_back(&mut gs, &views, |s| {
            s["run"] = run;
            s["rng"] = rng;
        })
        .unwrap();
        assert_eq!(gs.rng.seed_str(), "OTHER");
        // A section's own checks, with the snapshot's paths.
        let mut game = view(&gs, "game").unwrap();
        game["dollars"] = json!("lots");
        let e = write_back(&mut gs, &[("game", game.clone())], |s| s["game"] = game).unwrap_err();
        assert_eq!(e.0, "$.game.dollars: expected a number, got \"lots\"");
        let mut hand = view(&gs, "hand").unwrap();
        hand[0]["edition"] = json!({"type": "shiny", "shiny": true});
        let e = write_back(&mut gs, &[("hand", hand.clone())], |s| {
            s["areas"]["hand"] = hand;
        })
        .unwrap_err();
        assert_eq!(e.0, "$.areas.hand[0].edition: unknown edition \"shiny\"");
        // The phase stays, and the schema.
        let e = replace_views(&mut gs, &[("phase", &json!("shop"))]).unwrap_err();
        assert_eq!(
            e.0,
            "$.phase: the snapshot is at shop, the run at blind_select"
        );
        replace_views(&mut gs, &[("phase", &json!("blind_select"))]).unwrap();
        let e = replace_views(&mut gs, &[("schema", &json!("jackdaw.snapshot/0"))]).unwrap_err();
        assert_eq!(e.0, "unsupported schema \"jackdaw.snapshot/0\"");
    }

    #[test]
    fn views_are_named_once() {
        let mut gs = import(&run_snapshot()).unwrap();
        let before = export(&gs);
        let hand = view(&gs, "hand").unwrap();
        let areas = view(&gs, "areas").unwrap();
        let sim = view(&gs, "sim").unwrap();
        let cases = [
            (vec![("nope", &hand)], "unknown view \"nope\""),
            (
                vec![("hand", &hand), ("hand", &hand)],
                "view \"hand\" given twice",
            ),
            (
                vec![("areas", &areas), ("hand", &hand)],
                "views \"areas\" and \"hand\" overlap",
            ),
            (
                vec![("sim", &sim), ("last_score", &Value::Null)],
                "views \"sim\" and \"last_score\" overlap",
            ),
        ];
        for (views, want) in cases {
            assert_eq!(replace_views(&mut gs, &views).unwrap_err().0, want);
            assert_eq!(export(&gs), before);
        }
    }

    #[test]
    fn writing_the_rng_keeps_its_roll_bound() {
        let mut gs = import(&run_snapshot()).unwrap();
        gs.rng.set_bound(Some(crate::rng::RollBound::Low));
        let mut rng = view(&gs, "rng").unwrap();
        rng["hashed_seed"] = json!(0.5);
        replace_views(&mut gs, &[("rng", &rng)]).unwrap();
        assert_eq!(gs.rng.hashed_seed(), 0.5);
        assert_eq!(gs.rng.bound(), Some(crate::rng::RollBound::Low));
    }
}

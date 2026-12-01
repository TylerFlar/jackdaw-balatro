//! The end of a round: `end_round` (state_events.lua:87-288), round evaluation
//! (`G.FUNCS.evaluate_round`, state_events.lua:1135-1208) and the per-round resets
//! (common_events.lua:2271-2324).

use crate::area::AreaId;
use crate::event::Event;
use crate::game::{Game, LuaState};
use crate::hand_eval::HandType;
use crate::joker::{Ctx, Kind};
use crate::state::BlindSlot;
use crate::trace::{CashOutKind, CashOutRow};

impl Game {
    /// `juice_card_until`'s checks (common_events.lua:1156-1161): a joker's shake stops for good
    /// once its condition fails. DNA's holds while no hand has been played this round
    /// (card.lua:2484), Trading Card's while no discard has been used (card.lua:2488), Loyalty
    /// Card's while its next hand gives the x mult (card.lua:3643), and Invisible Joker's until
    /// it is gone (card.lua:2937). Run as a step comes to rest: none of them fails and holds
    /// again within one step, so this stops each shake where the game would.
    pub(crate) fn settle_juice(&mut self) {
        let hands_played = self.gs.current_round.hands_played;
        let discards_used = self.gs.current_round.discards_used;
        self.gs.areas.jokers_mut().for_each(|c| {
            if c.juice {
                c.juice = match c.name() {
                    "DNA" => hands_played == 0.0,
                    "Trading Card" => discards_used == 0.0,
                    "Loyalty Card" => c.ability.loyalty_remaining.get() == Some(0.0),
                    "Invisible Joker" => true,
                    _ => false,
                };
            }
        });
    }

    /// `end_round()`: queued.
    pub(crate) fn end_round(&mut self) {
        self.queue(Event::EndRound);
    }

    /// `end_round`'s event (state_events.lua:91-286).
    pub(crate) fn end_round_body(&mut self) {
        // `G.RESET_JIGGLES = true` (state_events.lua:95): Trading Card's shake checks it
        // (card.lua:2488), so it stops with the round. `new_round` clears it, and only the next
        // round's first hand drawn starts the shake again.
        self.gs.areas.jokers_mut().for_each(|c| {
            if c.name() == "Trading Card" {
                c.juice = false;
            }
        });
        let blind_chips = self.gs.blind.as_ref().map_or(0.0, |b| b.chips);
        let mut game_over = crate::lua::sub(self.gs.chips, blind_chips) < 0.0;
        for id in self.gs.areas.ids(AreaId::Jokers) {
            let mut ctx = Ctx::new(Kind::EndOfRound);
            ctx.game_over = game_over;
            if let Some(ret) = self.calculate_joker(id, &mut ctx)
                && ret.saved
            {
                game_over = false;
            }
            self.calculate_rental(id);
            self.calculate_perishable(id);
        }
        let boss = self.blind_type() == Some(BlindSlot::Boss);
        if self.gs.round_resets.ante == self.gs.win_ante && boss {
            self.gs.won = true;
        }
        if game_over {
            // The rent and the self-destructions queued above never run (G265).
            self.game_over();
            return;
        }
        self.gs.unused_discards += self.gs.current_round.discards_left;
        if boss {
            // The most played hand. The loop never updates `_order` (it stays 100), so every
            // tie replaces the pick: the most played hand that `pairs` visits last wins.
            let mut best = (HandType::HighCard, -1.0);
            for h in crate::hand_eval::PAIRS_ORDER {
                let played = self.gs.hand(h).played;
                if played >= best.1 {
                    best = (h, played);
                }
            }
            self.gs.current_round.most_played_poker_hand = best.0;
        }
        for id in self.gs.areas.ids(AreaId::Hand) {
            self.end_of_round_hand_card(id);
        }
        self.draw_from_hand_to_discard();
        if boss {
            if let Some(ante) = self.modifier_num("set_eternal_ante")
                && self.gs.round_resets.ante == ante
            {
                self.gs.areas.jokers_mut().for_each(|c| {
                    c.set_eternal(true);
                });
            }
            if let Some(ante) = self.modifier_num("set_joker_slots_ante")
                && self.gs.round_resets.ante == ante
            {
                self.gs.joker_slots = 0.0;
            }
            self.queue(Event::EaseAnte(1.0));
        }
        self.queue(Event::DiscardToDeck);
        self.queue(Event::EndRoundFinal);
    }

    /// A numeric `G.GAME.modifiers[key]`.
    pub(crate) fn modifier_num(&self, key: &str) -> Option<f64> {
        self.gs.modifiers.get(key).and_then(|v| v.as_num())
    }

    /// The end-of-round effects of one held card (state_events.lua:171-233): Gold Cards pay,
    /// Blue Seals make the last hand's Planet, Red Seals and Mime repeat them.
    fn end_of_round_hand_card(&mut self, id: u32) {
        // reps = {1}; repetitions are appended during the first pass only.
        let mut reps = 1usize;
        let mut j = 0;
        while j < reps {
            let mut effects = vec![self.get_end_of_round_effect(id)];
            for k in self.gs.areas.ids(AreaId::Jokers) {
                let mut ctx = Ctx::new(Kind::EndOfRound);
                ctx.cardarea = Some(AreaId::Hand);
                ctx.other_card = Some(id);
                ctx.individual = true;
                if let Some(ret) = self.calculate_joker(k, &mut ctx) {
                    effects.push(ret);
                }
            }
            if j == 0 {
                // Red Seal: only when the card has an effect.
                let has_effect = !effects[0].is_empty() || effects.len() > 1;
                if has_effect && let Some(n) = self.red_seal_repetitions(id) {
                    reps += n;
                }
                let card_effects: Vec<bool> = effects.iter().map(|e| !e.is_empty()).collect();
                for k in self.gs.areas.ids(AreaId::Jokers) {
                    let mut ctx = Ctx::new(Kind::EndOfRound);
                    ctx.cardarea = Some(AreaId::Hand);
                    ctx.other_card = Some(id);
                    ctx.repetition = true;
                    ctx.card_effects = &card_effects;
                    if let Some(ret) = self.eval_joker(k, &mut ctx) {
                        reps += ret.repetitions.unwrap_or(0.0) as usize;
                    }
                }
            }
            for e in &effects {
                if let Some(d) = e.h_dollars {
                    self.queue(Event::EaseDollars(d));
                }
            }
            j += 1;
        }
    }

    /// `Card:get_end_of_round_effect()` (card.lua:1033-1066).
    pub(crate) fn get_end_of_round_effect(&mut self, id: u32) -> crate::scoring::Effect {
        let mut ret = crate::scoring::Effect::default();
        let Some(c) = self.gs.areas.card(id) else {
            return ret;
        };
        if c.debuff {
            return ret;
        }
        if c.ability.h_dollars > 0.0 {
            ret.h_dollars = Some(c.ability.h_dollars);
            ret.card = Some(id);
        }
        if c.seal == Some(crate::card::Seal::Blue)
            && (self.gs.areas.consumables().len() as f64) + self.rt.consumeable_buffer
                < self.gs.consumable_slots
        {
            self.rt.consumeable_buffer += 1.0;
            self.queue(Event::BlueSealPlanet);
            ret.effect = true;
        }
        ret
    }

    /// `eval_card(card, {repetition_only = true, ...}).seals.repetitions`: a Red Seal repeats
    /// the card once.
    pub(crate) fn red_seal_repetitions(&self, id: u32) -> Option<usize> {
        let c = self.gs.areas.card(id)?;
        (!c.debuff && c.seal == Some(crate::card::Seal::Red)).then_some(1)
    }

    /// `Card:calculate_rental()` (card.lua:2271-2276).
    fn calculate_rental(&mut self, id: u32) {
        if self.gs.areas.card(id).is_some_and(|c| c.ability.rental) {
            self.queue(Event::EaseDollars(-self.gs.rental_rate));
        }
    }

    /// `Card:calculate_perishable()` (card.lua:2278-2289).
    fn calculate_perishable(&mut self, id: u32) {
        let Some(c) = self.gs.areas.card_mut(id) else {
            return;
        };
        let tally = c.ability.perish_tally.unwrap_or(0.0);
        if c.ability.perishable && tally > 0.0 {
            if tally == 1.0 {
                c.ability.perish_tally = crate::card::OptF64::some(0.0);
                // `self:set_debuff()` with no argument: the spent-perishable branch debuffs.
                self.set_debuff(id, false);
            } else {
                c.ability.perish_tally = crate::card::OptF64::some(tally - 1.0);
            }
        }
    }

    /// `end_round`'s last event (state_events.lua:251-283).
    pub(crate) fn end_round_final(&mut self) {
        self.set_state(LuaState::RoundEval, false);
        match self.rt.round_blind {
            Some(b) if Game::is_small(b) => {
                self.gs
                    .round_resets
                    .set_blind_state(BlindSlot::Small, "Defeated");
            }
            Some(b) if Game::is_big(b) => {
                self.gs
                    .round_resets
                    .set_blind_state(BlindSlot::Big, "Defeated");
            }
            _ => {
                self.gs.current_round.voucher = self.get_next_voucher_key(false);
                self.gs
                    .round_resets
                    .set_blind_state(BlindSlot::Boss, "Defeated");
                for a in AreaId::PLAYING {
                    self.gs.areas.get_mut(a).for_each(|c| {
                        c.ability.played_this_ante = false;
                    });
                }
            }
        }
        if let Some(t) = self.gs.round_resets.temp_handsize.take() {
            self.change_size(AreaId::Hand, -t);
        }
        if self.gs.round_resets.temp_reroll_cost.take().is_some() {
            self.calculate_reroll_cost(true);
        }
        self.reset_idol_card();
        self.reset_mail_rank();
        self.reset_ancient_card();
        self.reset_castle_card();
        for a in AreaId::PLAYING {
            self.gs.areas.get_mut(a).for_each(|c| {
                c.ability.discarded = false;
                c.ability.forced_selection = false;
            });
        }
    }

    /// A per-round pick (`pseudorandom_element` with `pseudoseed(key .. ante)`) among the
    /// playing cards that aren't Stone Cards, drawn only when there is one.
    fn non_stone_pick(&mut self, key: &str) -> Option<crate::card::Base> {
        // Marble's pending stones are Stone Cards: the areas hold every other playing card.
        // The candidates' sort ids as a bitmap (sort ids stay below the next one to hand out).
        let words = (self.gs.sim.next_sort_id as usize).div_ceil(64).max(1);
        let mut inline = [0u64; 32];
        let mut spill: Vec<u64> = Vec::new();
        let bits: &mut [u64] = if words <= inline.len() {
            &mut inline[..words]
        } else {
            spill.resize(words, 0);
            &mut spill
        };
        let mut n = 0;
        for c in self.playing_cards() {
            if !c.is_stone() {
                let id = c.sort_id as usize;
                bits[id / 64] |= 1 << (id % 64);
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        // `pseudorandom_element` sorts cards by sort id: the pick is the r-th smallest.
        let mut r = crate::rng::element_index(n, self.ante_seed(key)) as u32;
        let mut pick = 0;
        for (w, &word) in bits.iter().enumerate() {
            let ones = word.count_ones();
            if r < ones {
                let mut word = word;
                for _ in 0..r {
                    word &= word - 1;
                }
                pick = (w * 64) as u32 + word.trailing_zeros();
                break;
            }
            r -= ones;
        }
        Some(
            self.gs
                .areas
                .card(pick)
                .and_then(|c| c.base)
                .expect("playing card"),
        )
    }

    /// `pseudoseed(key .. ante)`.
    fn ante_seed(&mut self, key: &str) -> f64 {
        let k = crate::rng::Key::new(key).n(self.gs.round_resets.ante);
        self.gs.rng.seed(&k)
    }

    /// `reset_idol_card()` (common_events.lua:2271-2286).
    pub(crate) fn reset_idol_card(&mut self) {
        use crate::card::{Rank, Suit};
        self.gs.current_round.idol_card = (Suit::Spades, Rank::Ace);
        if let Some(base) = self.non_stone_pick("idol") {
            self.gs.current_round.idol_card = (base.suit, base.value);
        }
    }

    /// `reset_mail_rank()` (common_events.lua:2288-2301).
    pub(crate) fn reset_mail_rank(&mut self) {
        self.gs.current_round.mail_card = crate::card::Rank::Ace;
        if let Some(base) = self.non_stone_pick("mail") {
            self.gs.current_round.mail_card = base.value;
        }
    }

    /// `reset_ancient_card()` (common_events.lua:2303-2310).
    pub(crate) fn reset_ancient_card(&mut self) {
        use crate::card::Suit;
        let current = self.gs.current_round.ancient_card;
        let mut suits = [Suit::Spades; 4];
        let mut n = 0;
        for s in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
            if Some(s) != current {
                suits[n] = s;
                n += 1;
            }
        }
        let seed = self.ante_seed("anc");
        self.gs.current_round.ancient_card = Some(suits[crate::rng::element_index(n, seed)]);
    }

    /// `reset_castle_card()` (common_events.lua:2312-2324).
    pub(crate) fn reset_castle_card(&mut self) {
        self.gs.current_round.castle_card = crate::card::Suit::Spades;
        if let Some(base) = self.non_stone_pick("cas") {
            self.gs.current_round.castle_card = base.suit;
        }
    }

    /// `G.FUNCS.evaluate_round()` (state_events.lua:1135-1208): the cash-out total. With
    /// recording on, each `add_round_eval_row` it makes is a [`CashOutRow`] of
    /// [`Game::last_cash_out`].
    pub(crate) fn evaluate_round(&mut self) {
        self.trace_cash_out();
        let mut dollars = 0.0;
        let blind = self.gs.blind.clone();
        let beaten = blind
            .as_ref()
            .is_some_and(|b| crate::lua::sub(self.gs.chips, b.chips) >= 0.0);
        if beaten {
            dollars += blind.as_ref().map_or(0.0, |b| b.dollars);
        }
        if let Some(b) = blind.as_ref() {
            // Mr. Bones saved the run: the row pays nothing (`saved = true`).
            self.record_cash_out(|| CashOutRow {
                blind: b.key,
                chips: Some(b.chips),
                saved: !beaten,
                ..CashOutRow::new(CashOutKind::Blind, if beaten { b.dollars } else { 0.0 })
            });
        }
        self.queue(Event::BlindDefeat);
        self.back_trigger_eval();
        let cr = &self.gs.current_round;
        let (hands_left, discards_left) = (cr.hands_left, cr.discards_left);
        if hands_left > 0.0 && self.gs.modifier("no_extra_hand_money").is_none() {
            let per = self.modifier_num("money_per_hand").unwrap_or(1.0);
            dollars += hands_left * per;
            self.record_cash_out(|| CashOutRow {
                count: Some(hands_left),
                per: Some(per),
                ..CashOutRow::new(CashOutKind::Hands, hands_left * per)
            });
        }
        if discards_left > 0.0
            && let Some(per) = self.modifier_num("money_per_discard")
        {
            dollars += discards_left * per;
            self.record_cash_out(|| CashOutRow {
                count: Some(discards_left),
                per: Some(per),
                ..CashOutRow::new(CashOutKind::Discards, discards_left * per)
            });
        }
        for id in self.gs.areas.ids(AreaId::Jokers) {
            if let Some(d) = self.calculate_dollar_bonus(id) {
                dollars += d;
                self.record_cash_out(|| CashOutRow {
                    card: Some(id),
                    ..CashOutRow::new(CashOutKind::Joker, d)
                });
            }
        }
        dollars += self.apply_tags_eval();
        if self.gs.dollars >= 5.0 && self.gs.modifier("no_interest").is_none() {
            let held = crate::lua::floor(self.gs.dollars / 5.0).min(self.gs.interest_cap / 5.0);
            let interest = self.gs.interest_amount * held;
            dollars += interest;
            let (per, cap) = (self.gs.interest_amount, self.gs.interest_cap);
            self.record_cash_out(|| CashOutRow {
                count: Some(held),
                per: Some(per),
                max: Some(per * cap / 5.0),
                ..CashOutRow::new(CashOutKind::Interest, interest)
            });
        }
        self.record_cash_out_total(dollars);
        self.queue(Event::SetCashout(dollars));
    }

    /// `Card:calculate_dollar_bonus()` (card.lua:1655-1679).
    pub(crate) fn calculate_dollar_bonus(&mut self, id: u32) -> Option<f64> {
        let c = self.gs.areas.card(id)?;
        if c.debuff || !c.is_joker() {
            return None;
        }
        let a = &c.ability;
        match c.name() {
            "Golden Joker" => a.extra.num(),
            "Cloud 9" => {
                let tally = self.nine_tally();
                (tally > 0.0).then(|| a.extra.num().unwrap_or(0.0) * tally)
            }
            "Rocket" => a.extra.table().and_then(|t| t.num("dollars")),
            "Satellite" => {
                let planets = self
                    .gs
                    .consumeable_usage
                    .by_key
                    .keys()
                    .filter(|k| {
                        jackdaw_data::center_by_key(k)
                            .is_some_and(|c| c.get().set == jackdaw_data::CenterSet::Planet)
                    })
                    .count() as f64;
                (planets > 0.0).then(|| a.extra.num().unwrap_or(0.0) * planets)
            }
            "Delayed Gratification" => {
                let cr = &self.gs.current_round;
                (cr.discards_used == 0.0 && cr.discards_left > 0.0)
                    .then(|| cr.discards_left * a.extra.num().unwrap_or(0.0))
            }
            _ => None,
        }
    }

    /// Cloud 9's `nine_tally` (per frame, card.lua:4191-4196): playing cards with rank 9.
    pub(crate) fn nine_tally(&self) -> f64 {
        self.playing_cards()
            .filter(|c| c.get_id() == Some(9))
            .count() as f64
    }
}

//! Shared offline personas. The tactical sampler replaces all unseen opponent cards
//! before simulating and uses only public actions to learn across hands.

use rand::{seq::SliceRandom, Rng};
use serde::{Deserialize, Serialize};
use truco_engine::{state::Visibility, Action, Card, Match, Rank, Suit, MATCH_TARGET};

use crate::{
    heuristic::{cards::card_strength, reasoning::single_choice_decision},
    BotDecision, BotError, BotTurn,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Persona {
    Bento,
    Zeca,
    Lucia,
    Helena,
}

impl Persona {
    /// Player-facing names; serialized IDs remain stable across name changes.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Bento => "Augusto",
            Self::Zeca => "Dante",
            Self::Lucia => "Clara",
            Self::Helena => "Helena",
        }
    }
}

/// Match-scoped evidence. Clients record each successful opposing action once,
/// including the final action of a hand, and reset this when starting a match.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PersonaMemory {
    pub raises: u32,
    pub folds: u32,
    pub accepts: u32,
    pub face_up_plays: u32,
    pub face_down_plays: u32,
}

impl PersonaMemory {
    pub fn observe_opponent_action(&mut self, action: &Action) {
        let count = match action {
            Action::Raise { .. } => &mut self.raises,
            Action::Fold => &mut self.folds,
            Action::AcceptRaise => &mut self.accepts,
            Action::PlayFaceUp { .. } => &mut self.face_up_plays,
            Action::PlayFaceDown { .. } => &mut self.face_down_plays,
            _ => return,
        };
        *count = count.saturating_add(1);
    }

    pub fn observe_human_action(&mut self, action: &Action) {
        self.observe_opponent_action(action);
    }

    fn fold_rate(&self) -> f64 {
        (self.folds as f64 + 2.0)
            / (self.folds as f64 + self.accepts as f64 + self.raises as f64 * 0.35 + 5.0)
    }

    fn raise_rate(&self) -> f64 {
        (self.raises as f64 + 1.0)
            / (self.raises as f64 + self.face_up_plays as f64 + self.face_down_plays as f64 + 6.0)
    }
}

const SAMPLE_COUNT: usize = 48;
const RANKS: [Rank; 10] = [
    Rank::Four,
    Rank::Five,
    Rank::Six,
    Rank::Seven,
    Rank::Queen,
    Rank::Jack,
    Rank::King,
    Rank::Ace,
    Rank::Two,
    Rank::Three,
];
const SUITS: [Suit; 4] = [Suit::Diamonds, Suit::Spades, Suit::Hearts, Suit::Clubs];

/// Choose using own cards, visible plays, round outcomes, stakes and opposing
/// public action frequencies. Hidden-card assignments are sampled without replacement.
pub fn choose_persona_decision<R: Rng>(
    persona: Persona,
    memory: &mut PersonaMemory,
    turn: &BotTurn,
    rng: &mut R,
) -> Result<BotDecision, BotError> {
    let hand = turn.view.hand.as_ref().ok_or(BotError::NoLegalActions)?;
    let turnup = turn.turnup.as_ref().ok_or(BotError::NoLegalActions)?;
    if turn.legal_actions.is_empty() {
        return Err(BotError::NoLegalActions);
    }
    if turn.legal_actions.len() == 1 {
        return Ok(single_choice_decision(
            turn.legal_actions[0].clone(),
            "Only one legal action.".into(),
        ));
    }
    let public = &hand.public_state;
    let pending = public.pending_raise.as_ref();
    let stake = pending.map_or(public.hand_value, |raise| raise.to);
    let (own, other) = if turn.player == 0 {
        (turn.view.score.zero, turn.view.score.one)
    } else {
        (turn.view.score.one, turn.view.score.zero)
    };
    let mut plays = Vec::new();
    for action in &turn.legal_actions {
        if matches!(
            action,
            Action::PlayFaceUp { .. } | Action::PlayFaceDown { .. }
        ) {
            plays.push(action.clone());
        }
    }
    let exposed = pending.is_some() && hand.hand.is_empty();
    let (estimates, allow_raise) = estimate_wins(turn, memory, persona, &plays, exposed, rng)?;
    let confidence = estimates.iter().copied().fold(0.0, f64::max);
    let win = |points: u8| match_equity(own.saturating_add(points), other);
    let lose = |points: u8| match_equity(own, other.saturating_add(points));
    let equity = |p: f64, points: u8| p * win(points) + (1.0 - p) * lose(points);
    let spread = (win(stake) - lose(stake)).max(0.01);
    let fold_rate = match persona {
        Persona::Helena => memory.fold_rate(),
        Persona::Zeca => 0.43,
        Persona::Lucia => 0.30,
        Persona::Bento => 0.38,
    };
    let mut options = Vec::new();
    for action in &turn.legal_actions {
        let score = match action {
            Action::PlayFaceUp { card_id } | Action::PlayFaceDown { card_id } => {
                let index = plays
                    .iter()
                    .position(|play| play == action)
                    .expect("play candidate");
                let strength = hand
                    .hand
                    .iter()
                    .find(|card| &card.id == card_id)
                    .map_or(0.0, |card| card_strength(card, turnup) as f64 / 13.0);
                let hidden = matches!(action, Action::PlayFaceDown { .. });
                // Influence close tactical choices only. A face-down card cannot win a round.
                let tie_break = match persona {
                    Persona::Bento => -0.025 * strength - if hidden { 0.045 } else { 0.0 },
                    Persona::Zeca => 0.045 * strength - if hidden { 0.02 } else { 0.0 },
                    Persona::Lucia => -0.075 * strength + if hidden { 0.04 } else { 0.0 },
                    Persona::Helena => -0.035 * strength + if hidden { 0.015 } else { 0.0 },
                };
                equity(estimates[index], stake) + spread * tie_break
            }
            Action::AcceptRaise => {
                equity(confidence, stake)
                    + spread
                        * match persona {
                            Persona::Zeca => 0.035,
                            Persona::Lucia => 0.015,
                            Persona::Bento | Persona::Helena => 0.0,
                        }
            }
            Action::Fold => lose(pending.map_or(stake, |raise| raise.previous_value)),
            Action::AcceptEleven => equity(confidence, 3),
            Action::FoldEleven => lose(1),
            // With our last card on the table the opponent knows the outcome.
            // Bluffing only drives away losing replies.
            Action::Raise { .. } if !allow_raise => continue,
            Action::Raise { to } => {
                // Fold equity and showdown equity both matter, including the previous
                // stake secured on a fold. Avoid paying for a pointless escalation.
                let effective_fold = (fold_rate + (confidence - 0.5) * 0.25).clamp(0.04, 0.94);
                // Players who call are usually stronger than the original unseen-card
                // distribution. Discount the chance of winning against that subset.
                let called_win = confidence - confidence * (1.0 - confidence) * 0.65;
                let mut value =
                    effective_fold * win(stake) + (1.0 - effective_fold) * equity(called_win, *to);
                let early = public.completed_rounds.is_empty();
                let jitter = rng.gen_range(-0.055..0.055) * spread;
                value += spread
                    * match persona {
                        Persona::Bento => {
                            if confidence >= 0.65 {
                                -0.02
                            } else {
                                -0.6
                            }
                        }
                        Persona::Zeca => {
                            if pending.is_some() && confidence < 0.55 {
                                -0.4
                            } else if confidence < 0.50 && stake == 1 {
                                0.18
                            } else {
                                0.05
                            }
                        }
                        Persona::Lucia => {
                            // Leave room for Truco on a strong opening lead.
                            // Keep some direct bids so a raise can still signal strength.
                            let leading = public.current_round.plays.is_empty();
                            if early
                                && leading
                                && pending.is_none()
                                && stake == 1
                                && confidence >= 0.70
                                && rng.gen_bool(0.8)
                            {
                                continue;
                            }
                            // Only spring the trap on a first offer after our
                            // lead. Calling preserves a later raise on closer hands.
                            let invited = early
                                && pending.is_some()
                                && stake == 3
                                && public
                                    .current_round
                                    .plays
                                    .first()
                                    .is_some_and(|play| play.player == turn.player);
                            if invited {
                                if confidence < 0.85 || own.saturating_add(stake) >= MATCH_TARGET {
                                    continue;
                                }
                                0.12
                            } else if confidence < 0.52 {
                                -0.25
                            } else if early {
                                -0.36
                            } else {
                                0.07
                            }
                        }
                        Persona::Helena => {
                            let risk = if confidence < 0.58 && pending.is_some() {
                                0.35
                            } else {
                                0.0
                            };
                            -0.025 - 0.20 * memory.raise_rate() - risk
                        }
                    }
                    + jitter;
                if own.saturating_add(stake) >= MATCH_TARGET && pending.is_none() {
                    // Winning the present stake already wins the match.
                    value -= spread * 0.60;
                }
                value
            }
            Action::ConcedeHand => f64::NEG_INFINITY,
        };
        options.push((action, score));
    }
    let (action, _) = options
        .into_iter()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .ok_or(BotError::NoLegalActions)?;
    Ok(single_choice_decision(action.clone(), format!(
        "{}: estimated best showdown win rate {:.0}%, score {own}-{other}, stake {stake}, opponent fold estimate {:.0}%.",
        persona.display_name(), confidence * 100.0, fold_rate * 100.0,
    )))
}

/// Approximate match equity by a fair race for the remaining points, with
/// terminal match outcomes always valued at exactly zero or one.
fn match_equity(own: u8, other: u8) -> f64 {
    let mut grid = [[0.0; MATCH_TARGET as usize + 1]; MATCH_TARGET as usize + 1];
    let target = MATCH_TARGET as usize;
    grid[target][..target].fill(1.0);
    for a in (0..target).rev() {
        for b in (0..target).rev() {
            grid[a][b] = (grid[a + 1][b] + grid[a][b + 1]) * 0.5;
        }
    }
    grid[own.min(MATCH_TARGET) as usize][other.min(MATCH_TARGET) as usize]
}

fn estimate_wins<R: Rng>(
    turn: &BotTurn,
    memory: &PersonaMemory,
    persona: Persona,
    plays: &[Action],
    exposed: bool,
    rng: &mut R,
) -> Result<(Vec<f64>, bool), BotError> {
    let root = turn
        .match_state
        .current_hand
        .as_ref()
        .ok_or(BotError::NoLegalActions)?;
    let state = &root.state;
    let player = turn.player;
    let mut known = vec![(state.turnup.rank, state.turnup.suit)];
    let mut known_ids: Vec<&str> = state
        .hands
        .player(player)
        .iter()
        .map(|card| card.id.as_ref())
        .collect();
    known.extend(
        state
            .hands
            .player(player)
            .iter()
            .map(|card| (card.rank, card.suit)),
    );
    let previous = state
        .completed_rounds
        .iter()
        .flat_map(|round| round.plays.iter());
    for play in previous.chain(&state.current_round.plays) {
        if play.player == player || play.visibility == Visibility::Up {
            known.push((play.card.rank, play.card.suit));
            known_ids.push(play.card.id.as_ref());
        }
    }
    // Synthetic identifiers must not collide with an arbitrary visible or own ID.
    let mut sample_prefix = String::from("persona-sample-");
    while known_ids.iter().any(|id| id.starts_with(&sample_prefix)) {
        sample_prefix.push('_');
    }
    let mut available: Vec<_> = RANKS
        .iter()
        .flat_map(|rank| SUITS.iter().map(move |suit| (*rank, *suit)))
        .filter(|face| !known.contains(face))
        .collect();
    let mut wins = vec![0.0; plays.len().max(1)];
    let mut total = 0.0;
    // With only one reply left, put each possible card first exactly once.
    // Earlier face-down discards need distinct placeholders but their identities
    // cannot affect the result. Never infer certainty from a random sample.
    let trials = if exposed {
        available.len()
    } else {
        SAMPLE_COUNT
    };
    let mut allow_raise = true;
    for _ in 0..trials {
        if exposed {
            available.rotate_left(1);
        } else {
            available.shuffle(rng);
        }
        let mut faces = available.iter();
        let mut simulated = turn.match_state.clone();
        let simulated_hand = &mut simulated.current_hand.as_mut().expect("active hand").state;
        let opponent = if player == 0 {
            &mut simulated_hand.hands.one
        } else {
            &mut simulated_hand.hands.zero
        };
        // The number of cards left is public. Neither their original faces nor their
        // identifiers influence the simulated search or the opponent model.
        for (index, card) in opponent.iter_mut().enumerate() {
            let &(rank, suit) = faces.next().ok_or(BotError::NoLegalActions)?;
            *card = Card {
                id: format!("{sample_prefix}hand-{index}").into(),
                rank,
                suit,
            };
        }
        let opponent_strength = opponent
            .iter()
            .map(|card| card_strength(card, &state.turnup) as f64)
            .sum::<f64>()
            / opponent.len().max(1) as f64
            / 13.0;
        let previous = simulated_hand
            .completed_rounds
            .iter_mut()
            .flat_map(|round| round.plays.iter_mut());
        for (index, play) in previous
            .chain(&mut simulated_hand.current_round.plays)
            .enumerate()
        {
            if play.player != player && play.visibility == Visibility::Down {
                let &(rank, suit) = faces.next().ok_or(BotError::NoLegalActions)?;
                play.card = Card {
                    id: format!("{sample_prefix}hidden-{index}").into(),
                    rank,
                    suit,
                };
            }
        }
        // A rare raiser is stronger evidence of a good hand than a habitual raiser.
        // This weighting is deliberately soft because bluffing is legal.
        let weight = if persona == Persona::Helena
            && state
                .pending_raise
                .as_ref()
                .is_some_and(|raise| raise.raised_by != player)
        {
            0.30 + opponent_strength * (4.5 - memory.raise_rate() * 4.0)
        } else {
            1.0
        };
        let mut game = Match::from_state(simulated)?;
        if plays.is_empty() {
            let accept = if state.pending_raise.is_some() {
                Action::AcceptRaise
            } else {
                Action::AcceptEleven
            };
            game.apply_action_for_current_player(&accept)?;
            if showdown_win(&game, player)? {
                wins[0] += weight;
            } else if exposed {
                allow_raise = false;
            }
        } else {
            for (index, play) in plays.iter().enumerate() {
                let mut next = game.clone();
                next.apply_action_for_current_player(play)?;
                if showdown_win(&next, player)? {
                    wins[index] += weight;
                }
            }
        }
        total += weight;
    }
    Ok((
        wins.into_iter().map(|wins| wins / total).collect(),
        allow_raise,
    ))
}

/// Perfect-information search on each hypothetical deal, with future raises
/// excluded. Both face-up and face-down plays retain the engine’s tie and round rules.
fn showdown_win(game: &Match, player: u8) -> Result<bool, BotError> {
    if let Some(winner) = game.current_hand().and_then(|hand| hand.hand_winner()) {
        return Ok(winner == player);
    }
    let maximizing = game.current_player() == Some(player);
    for action in game.strategic_legal_actions_for_current_player()? {
        if !matches!(
            action,
            Action::PlayFaceUp { .. } | Action::PlayFaceDown { .. }
        ) {
            continue;
        }
        let mut next = game.clone();
        next.apply_action_for_current_player(&action)?;
        if showdown_win(&next, player)? == maximizing {
            return Ok(maximizing);
        }
    }
    Ok(!maximizing)
}

//! Deterministic paired-deal match evaluation: cargo run --release -p truco-bot-core
//! --example persona_tournament -- 20
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use truco_bot_core::{choose_persona_decision, turn_for_match, Persona, PersonaMemory};
use truco_engine::{Action, Card, Hands, Match, Rank, Score, Suit, Turnup};

const PERSONAS: [Persona; 4] = [
    Persona::Bento,
    Persona::Zeca,
    Persona::Lucia,
    Persona::Helena,
];

#[derive(Clone, Copy, Default)]
struct Stats {
    matches: u32,
    wins: u32,
    actions: u32,
    raises: u32,
    early_raises: u32,
    weak_opening_raises: u32,
    folds: u32,
    accepts: u32,
    hidden: u32,
    plays: u32,
}

fn deal(rng: &mut StdRng) -> (Turnup, Hands) {
    let ranks = [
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
    let suits = [Suit::Diamonds, Suit::Spades, Suit::Hearts, Suit::Clubs];
    let mut deck: Vec<_> = ranks
        .iter()
        .flat_map(|rank| {
            suits.iter().map(move |suit| Card {
                id: format!("{rank:?}-{suit:?}").into(),
                rank: *rank,
                suit: *suit,
            })
        })
        .collect();
    deck.shuffle(rng);
    let turnup = Turnup {
        rank: deck[6].rank,
        suit: deck[6].suit,
    };
    let (zero, one) = (&deck[0..3], &deck[3..6]);
    (
        turnup,
        Hands {
            zero: zero.iter().cloned().collect(),
            one: one.iter().cloned().collect(),
        },
    )
}

fn main() {
    let pairs = std::env::args()
        .nth(1)
        .map_or(10, |arg| arg.parse::<u64>().expect("deal pair count"));
    let mut stats = [Stats::default(); 4];
    for left in 0..PERSONAS.len() {
        for right in left + 1..PERSONAS.len() {
            let mut wins = [0; 2];
            for seed in 0..pairs {
                for reverse in [false, true] {
                    let seats = if reverse {
                        [right, left]
                    } else {
                        [left, right]
                    };
                    let mut deal_rng = StdRng::seed_from_u64(seed + 900);
                    let mut rngs = [
                        StdRng::seed_from_u64(seed + 42),
                        StdRng::seed_from_u64(seed + 73),
                    ];
                    let mut memory = [PersonaMemory::default(), PersonaMemory::default()];
                    let mut game = Match::new(1, Score { zero: 0, one: 0 }).unwrap();
                    while game.winner().is_none() {
                        // Reusing the same shuffled deal stream in both matches and reversing
                        // seats controls the deal and lead advantage for each pairing.
                        let (turnup, hands) = deal(&mut deal_rng);
                        game.start_hand(turnup, hands).unwrap();
                        while let Some(player) = game.current_player() {
                            let seat = player as usize;
                            let turn = turn_for_match(&game, player).unwrap();
                            let action = choose_persona_decision(
                                PERSONAS[seats[seat]],
                                &mut memory[seat],
                                &turn,
                                &mut rngs[seat],
                            )
                            .unwrap()
                            .action;
                            let count = &mut stats[seats[seat]];
                            count.actions += 1;
                            match &action {
                                Action::Raise { .. } => {
                                    count.raises += 1;
                                    if turn
                                        .view
                                        .hand
                                        .as_ref()
                                        .unwrap()
                                        .public_state
                                        .completed_rounds
                                        .is_empty()
                                    {
                                        count.early_raises += 1;
                                        let hand = turn.view.hand.as_ref().unwrap();
                                        let turnup = turn.turnup.as_ref().unwrap();
                                        if hand.hand.len() == 3
                                            && hand.hand.iter().all(|card| {
                                                !card.is_manilha(turnup) && card.rank.index() < 8
                                            })
                                        {
                                            count.weak_opening_raises += 1;
                                        }
                                    }
                                }
                                Action::Fold | Action::FoldEleven => count.folds += 1,
                                Action::AcceptRaise | Action::AcceptEleven => count.accepts += 1,
                                Action::PlayFaceDown { .. } => {
                                    count.hidden += 1;
                                    count.plays += 1;
                                }
                                Action::PlayFaceUp { .. } => count.plays += 1,
                                _ => (),
                            }
                            game.apply_action(player, &action).unwrap();
                            memory[1 - seat].observe_opponent_action(&action);
                        }
                    }
                    let winner = seats[game.winner().unwrap() as usize];
                    stats[left].matches += 1;
                    stats[right].matches += 1;
                    stats[winner].wins += 1;
                    wins[usize::from(winner == right)] += 1;
                }
            }
            println!(
                "{} vs {}: {}-{}",
                PERSONAS[left].display_name(),
                PERSONAS[right].display_name(),
                wins[0],
                wins[1]
            );
        }
    }
    println!("Persona  wins/matches  raises/actions  early/raises  weak opening raises  folds/responses  hidden/plays");
    for (persona, count) in PERSONAS.iter().zip(stats) {
        println!(
            "{}  {}/{}  {}/{}  {}/{}  {}  {}/{}  {}/{}",
            persona.display_name(),
            count.wins,
            count.matches,
            count.raises,
            count.actions,
            count.early_raises,
            count.raises,
            count.weak_opening_raises,
            count.folds,
            count.folds + count.accepts,
            count.hidden,
            count.plays
        );
    }
}

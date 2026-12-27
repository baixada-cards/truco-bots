# truco-bot-core

Shared bot crate for gameplay-facing Truco bots.

## Purpose

- define shared bot turn/decision types and helper utilities
- host gameplay bot implementations such as random, simple, heuristic, and generic LLM bots
- depend only on the public `truco-engine` API surface

## Boundaries

- `truco-engine` owns rules, state, and tactical hidden-information analysis
- `truco-bots` owns provider-backed transport and catalog integrations
- this crate owns gameplay bot behavior layered on top of engine views and legal actions

## Offline personas

`choose_persona_decision` evaluates sampled deals using the player’s own cards,
public plays and round outcomes. Every unknown opponent card is replaced before
search; every hypothetical hand follows the authoritative engine’s play and
scoring rules. The score evaluation accounts for points needed to finish a
match, the cost of folding and accepting raises, and the likelihood of a fold.
Augusto values straightforward play and raises on stronger hands. Dante applies
more opening pressure, including bluffs. Clara conserves strong cards and
usually leads quietly with a strong hand. When the opponent then calls
Truco, she reserves immediate counters for very strong hands and skips
the counter if accepting already plays for the match. Helena adjusts both
raise pressure and the evidence of an opponent’s raise as their observed actions
accumulate. All four use the same tactical search and submit legal actions.

Clients should initialize `PersonaMemory::default()` for each new match, record
successful opponent actions with `observe_opponent_action` (including actions
that end a hand), and persist the memory between bot decisions and hands. The
memory is serde-serializable and contains no hidden cards or identifiers.

Run the paired-deal evaluation using a fixed seed stream:

```sh
cargo run --release -p truco-bot-core --example persona_tournament -- 30
```

Every pairing plays 60 matches (30 deal sequences with both seat assignments).
The following results cover 360 matches, with 180 appearances per persona.

Historical sample before Clara’s trap adjustment

| Persona | Wins | Raises / actions | Early raises / raises | Weak opening raises | Hidden / card plays |
| --- | ---: | ---: | ---: | ---: | ---: |
| Augusto | 91 | 648 / 2749 | 457 / 648 | 37 | 0 / 1548 |
| Dante | 72 | 754 / 2426 | 616 / 754 | 118 | 0 / 1244 |
| Clara | 87 | 653 / 2677 | 258 / 653 | 18 | 173 / 1473 |
| Helena | 110 | 621 / 3059 | 463 / 621 | 63 | 122 / 1614 |

A weak opening raise is made with all three cards still in hand, no manilhas,
and no natural 2s or 3s. This measures one observable subset of bluffs. The
match results measure this self-play evaluation, with a finite sample and a
fixed opponent pool.

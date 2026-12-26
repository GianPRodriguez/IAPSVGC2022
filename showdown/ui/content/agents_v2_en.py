"""Agent texts in English. Same structure as ``agents_v2_es`` (source of truth for ids, pairs and letters)."""
from __future__ import annotations

from typing import Dict, List

from showdown.ui.content import agents_v2_es as _es

AGENT_LETTERS: List[str] = _es.AGENT_LETTERS
PLAYABLE_LETTERS: List[str] = _es.PLAYABLE_LETTERS


def _merge(base: Dict[str, Dict], text: Dict[str, Dict]) -> Dict[str, Dict]:
    return {k: {**v, **text[k]} for k, v in base.items()}


FAMILIES: Dict[str, Dict[str, str]] = _merge(_es.FAMILIES, {
    'heuristica': {
        'nombre': 'Heuristic',
        'resumen': 'Hand-written rules. They do not train: they are as good as their rules. Each one has its own team '
                   'preview.',
    },
    'aprendizaje': {
        'nombre': 'Reinforcement learning',
        'resumen': 'Neural networks that learn by playing thousands of games. What they learn is stored in weights, so '
                   'they decide quickly.',
    },
    'planificacion': {
        'nombre': 'Search',
        'resumen': 'They keep no combat experience in weights: every turn they imagine many continuations and pick the '
                   'one that holds up best. They think longer per turn.',
    },
    'diversidad': {
        'nombre': 'Quality-diversity (QD)',
        'resumen': 'Instead of a single champion, they train a “museum” of different styles and keep the best of each. '
                   'The best one in the museum plays.',
    },
})

PREVIEWS: Dict[str, Dict[str, str]] = _merge(_es.PREVIEWS, {
    'random': {
        'nombre': 'Random preview',
        'como': 'Picks 4 of the 6 Pokémon at random, ignoring types and roles.',
        'entrena': 'No',
    },
    'greedy_solo': {
        'nombre': 'Type-based preview (greedy)',
        'como': 'Tries every group of 4 and every pair of leads, and keeps the one with the best type coverage against '
                'the opponent and the best resistance to its attacks (base stats break ties).',
        'entrena': 'No',
    },
    'expectimax_bayesian': {
        'nombre': 'Types + roles preview (dropped)',
        'como': 'Earlier Expectimax preview: besides types, it rewarded field roles (Tailwind, Trick Room, Fake Out, '
                'redirection) and the quality of the leads. It was dropped because it chose worse teams in our tests '
                '(−3.8 points against the type-based preview).',
        'entrena': 'No',
    },
    'team_preview_ppo': {
        'nombre': 'Masked PPO preview',
        'como': 'A network reads both open team sheets (OTS) and picks one of the 360 possible lineups (which 4 to '
                'bring and which 2 lead). In Reg M-D it also sees which field effects each lineup can set (weather, '
                'terrain, Trick Room, Tailwind). It learns by reinforcement: when the game is won, that choice becomes '
                'more likely. E and F share this preview.',
        'entrena': 'Yes (reinforcement, PPO)',
    },
    'team_preview_nash': {
        'nombre': 'Payoff Nash preview',
        'como': 'A network estimates how favorable each of our lineups is against each opposing lineup. A solver then '
                'looks for a mix of lineups that is hard to exploit (Nash equilibrium) instead of always repeating the '
                'same one.',
        'entrena': 'Yes (supervised network + solver)',
    },
    'search': {
        'nombre': 'Search-based preview',
        'como': 'Takes the best groups of 4 by type and, for each pair of leads, plays a few turns in its head against '
                'the most likely opposing lineups (with the same simulator used in combat). It keeps the lineup with '
                'the best average result. G and H share this preview.',
        'entrena': 'No (simulates on the spot)',
    },
    'team_preview_qd_pga': {
        'nombre': 'QD-PGA preview',
        'como': 'Trains an archive of 100 “rooms”, each holding the best preview policy for a different style. New '
                'variants come from mutating a policy or improving it with PPO.',
        'entrena': 'Yes (quality-diversity)',
    },
})

AGENTS_V2: Dict[str, Dict[str, object]] = _merge(_es.AGENTS_V2, {
    'A': {
        'nombre': 'Random',
        'preview_nombre': 'Random selection',
        'preview_como': 'Picks 4 of the 6 Pokémon and the 2 leads completely at random, ignoring types and roles.',
        'combate': 'Random',
        'subtitulo': 'Rolling a die over all legal moves',
        'analogia': 'In chess: you list the legal moves and pick one at random, without checking whether you win '
                    'material or expose your king.',
        'como_juega': 'Every turn it asks which moves and switches Showdown allows and draws one uniformly. It does '
                      'not learn or improve over time.',
        'entrena': 'No',
        'velocidad': 'Instant',
        'fuerte': 'Works as the minimum baseline: if an agent does not clearly beat it, something is broken.',
        'debil': 'Has no strategy or judgment at all.',
        'nota_tesis': 'Uniform baseline over legal actions; no opponent model.',
    },
    'B': {
        'nombre': 'Greedy per Pokémon',
        'preview_nombre': 'Type-based selection (greedy)',
        'preview_como': 'Evaluates every possible group of 4 Pokémon and its pairs of leads, and picks the one with '
                        'the best offensive coverage and defensive resistance against the opposing team (base stats '
                        'break ties).',
        'combate': 'Single greedy',
        'subtitulo': 'Maximize immediate damage, one piece at a time',
        'analogia': 'In chess: with each piece on its own, you capture whatever is worth most this turn and ignore '
                    'the rest of the board.',
        'como_juega': 'Each active Pokémon separately chooses the attack that, by a quick damage calculation, hurts '
                      'the opponent most this turn.',
        'entrena': 'No',
        'velocidad': 'Very fast',
        'fuerte': 'Direct, aggressive and deterministic; it punishes obvious mistakes at once.',
        'debil': 'Does not coordinate its two Pokémon or look at future turns.',
        'nota_tesis': 'Per-slot damage heuristic (factored); greedy T=1.',
    },
    'C': {
        'nombre': 'Joint greedy',
        'preview_nombre': 'Type-based selection (greedy)',
        'preview_como': 'Shares the type-chart selector of agent B: it picks the four Pokémon and the leads with the '
                        'best coverage and resistance against the opposing team.',
        'combate': 'Joint greedy',
        'subtitulo': 'The best combination of two pieces this turn',
        'analogia': 'In chess: you look at the bishop and the knight together and pick the pair of moves that scores '
                    'most right now.',
        'como_juega': 'Evaluates the possible action pairs of its two active Pokémon and keeps the pair that adds the '
                      'most damage and utility this turn.',
        'entrena': 'No',
        'velocidad': 'Fast',
        'fuerte': 'Coordinates both Pokémon: it focuses one target and avoids friendly fire.',
        'debil': 'Still short-sighted: it only optimizes the current turn.',
        'nota_tesis': 'Argmax over pairs of legal actions (2v2 synergy).',
    },
    'D': {
        'nombre': 'Expectimax',
        'preview_nombre': 'Type-based selection (greedy)',
        'preview_como': 'Uses the same type-chart selector as B and C, so all of its improvement comes from its '
                        'decisions in combat.',
        'combate': 'Bayesian expectimax',
        'subtitulo': 'Checking the best ideas under uncertainty',
        'analogia': 'In chess: an assistant suggests the best moves and you check which one still works against the '
                    'different possible replies.',
        'como_juega': 'Takes the best action pairs from the joint greedy agent and re-evaluates them by averaging over '
                      'chance (damage rolls, accuracy), the hidden sets of the opponent and its most likely replies.',
        'entrena': 'No (only parameter tuning)',
        'velocidad': 'Slow',
        'fuerte': 'Much more careful: it weighs protection, speed order and probabilistic risk.',
        'debil': 'Its horizon is still one turn, and it needs more computing time.',
        'nota_tesis': '1-ply expectimax anchored to the Top-K of Joint + beliefs over sets.',
    },
    'E': {
        'nombre': 'DDQN',
        'preview_nombre': 'Masked PPO',
        'preview_como': 'A neural network reads both open team sheets (OTS) and picks one of the 360 possible lineups '
                        '(which 4 to bring and which 2 lead). In Reg M-D it also takes into account the field effects '
                        'each lineup enables (weather, terrain, Trick Room, Tailwind). It learns by reinforcement, '
                        'rewarding the choices that lead to wins. Shared with F.',
        'combate': 'Double DQN',
        'subtitulo': 'A table of values learned by playing',
        'analogia': 'In chess: a player who, after thousands of games, senses how much each move is worth in each '
                    'position and plays the highest one.',
        'como_juega': 'A network estimates the value of each joint order for the two Pokémon (576 combinations) and '
                      'plays the best legal one. It learns by reusing games stored in memory, stabilized by a second '
                      '“slow” network that prevents overestimation.',
        'entrena': 'Yes (value-based reinforcement)',
        'velocidad': 'Fast',
        'fuerte': 'Makes use of large amounts of past experience and decides instantly in play.',
        'debil': 'Depends on what it saw in training; it can fail in rare situations.',
        'nota_tesis': 'Off-policy Q-learning with replay, online/target networks, joint output of 576.',
    },
    'F': {
        'nombre': 'PPO',
        'preview_nombre': 'Masked PPO',
        'preview_como': 'Shares the reinforcement-trained selection network of agent E: it picks one of the 360 '
                        'possible lineups from the open team sheets and the field synergies.',
        'combate': 'Masked PPO',
        'subtitulo': 'A policy that learns directly what to play',
        'analogia': 'In chess: instead of scoring every move, the player develops a style (“in this position I '
                    'usually play this”) and refines it little by little.',
        'como_juega': 'The network first picks the order of Pokémon 1 and then that of Pokémon 2 given the first, '
                      'hiding illegal moves before choosing. It learns from recent games and limits how much its '
                      'policy changes at each step.',
        'entrena': 'Yes (policy-based reinforcement)',
        'velocidad': 'Fast',
        'fuerte': 'Stable learning and natural coordination between the two orders of the turn.',
        'debil': 'Needs to generate many new games, since it does not reuse old experience.',
        'nota_tesis': 'On-policy autoregressive PPO slot1→slot2 with action masking and GAE.',
    },
    'G': {
        'nombre': 'MCTS + PUCT',
        'preview_nombre': 'Search-based selection',
        'preview_como': 'Filters the best groups of 4 by type chart and simulates the first turns of each pair of '
                        'leads against the most likely opposing lineups, picking the best on average. Shared with H.',
        'combate': 'MCTS + PUCT',
        'subtitulo': 'Calculating many lines with the clock running',
        'analogia': 'In chess: before moving you calculate many lines in your head; when time is up, you choose the '
                    'one that worked out most often.',
        'como_juega': 'Every turn it simulates many continuations, balances trying new moves with going deeper into '
                      'promising ones, and plays the most visited. It models the opponent by favoring its most '
                      'damaging attacks.',
        'entrena': 'No (fixed simulation budget)',
        'velocidad': 'Slow (depends on simulations)',
        'fuerte': 'Looks several turns ahead without any training, and its decisions are easy to interpret.',
        'debil': 'More simulations take more time; its opponent model is simple and does not foresee complex plans.',
        'nota_tesis': 'Open-loop MCTS with PUCT selection; no gradients in combat.',
    },
    'H': {
        'nombre': 'MCTS–Nash',
        'preview_nombre': 'Search-based selection',
        'preview_como': 'Shares the selector of agent G, based on simulating the first turns.',
        'combate': 'Simultaneous MCTS + Nash',
        'subtitulo': 'Calculating lines knowing that both sides move at once',
        'analogia': 'In rock-paper-scissors: deciding “what do I play” is not enough; you ask “if I mix A and B and '
                    'the opponent answers well, am I covered?”.',
        'como_juega': 'During the search it keeps a “my move × their move” table with the best options of each side, '
                      'fills it with simulations and solves it for an approximate equilibrium, since in VGC both '
                      'players choose at the same time.',
        'entrena': 'No (fixed simulation budget)',
        'velocidad': 'Slow',
        'fuerte': 'Models the opponent as a rational agent that also thinks and answers.',
        'debil': 'Each simulation costs more, and it only considers the best candidate options.',
        'nota_tesis': 'SM-MCTS with Top-K matrices per node and Nash/FP value backup.',
    },
    'I': {
        'nombre': 'QD-PPO',
        'preview_nombre': 'QD-PGA',
        'preview_como': 'Trains an archive of 100 “rooms”, each holding the best selection policy for a different '
                        'style. New variants come from mutating a policy or improving it with PPO. Shared by I, J '
                        'and K.',
        'combate': 'QD-PPO',
        'subtitulo': 'A museum of styles optimized with PPO',
        'analogia': 'In chess: a club that keeps the best specialist of each style (aggressive, positional, '
                    'defensive…) and trains copies to beat them.',
        'como_juega': 'Keeps 100 style cells. In each cycle it takes a champion, trains a copy with PPO and stores it '
                      'if it beats the one in its cell. The best champion of the whole archive plays.',
        'entrena': 'Yes (quality-diversity + PPO)',
        'velocidad': 'Fast',
        'fuerte': 'Explores several ways of winning instead of converging to a single style.',
        'debil': 'Training the whole archive is expensive, although only one champion plays in the end.',
        'nota_tesis': 'MAP-Elites 10×10 with PPO as the improvement operator.',
    },
    'J': {
        'nombre': 'QD-PGA',
        'preview_nombre': 'QD-PGA',
        'preview_como': 'Shares with I and K the archive of 100 selection styles trained with QD-PGA.',
        'combate': 'QD-PGA',
        'subtitulo': 'A museum of styles: random jumps plus guided improvement',
        'analogia': 'In chess: sometimes you try an odd opening out of curiosity, and sometimes you polish the line '
                    'you already master.',
        'como_juega': 'Works like QD-PPO, but each new copy comes, half and half, from a random mutation '
                      '(exploration) or from a PPO improvement (exploitation), judged by a shared “critic”.',
        'entrena': 'Yes (hybrid quality-diversity)',
        'velocidad': 'Fast',
        'fuerte': 'Mutations can find playing styles that gradients alone do not reach.',
        'debil': 'Random mutations waste part of the training budget.',
        'nota_tesis': 'PGA-MAP-Elites: Gaussian mutation / PPO, shared critic.',
    },
    'K': {
        'nombre': 'QD-PPGA',
        'preview_nombre': 'QD-PGA',
        'preview_como': 'Shares with I and J the archive of 100 selection styles trained with QD-PGA.',
        'combate': 'QD-PPGA',
        'subtitulo': 'A museum of styles aimed at filling gaps',
        'analogia': 'In chess: the club notices which styles are missing from its roster and trains the most similar '
                    'player to fill that gap.',
        'como_juega': 'It uses no mutations: every copy is improved with PPO, but half of the time the parent is the '
                      'champion closest to an empty or weak cell, to cover the missing styles.',
        'entrena': 'Yes (PPO-guided quality-diversity)',
        'velocidad': 'Fast',
        'fuerte': 'Combines stable improvement with explicit pressure to cover unexplored styles.',
        'debil': 'Without random jumps, its exploration may not reach as far.',
        'nota_tesis': 'PPGA: PPO-only emitters, parents chosen towards the frontier of the archive.',
    },
})


def agent_title(letter: str) -> str:
    """Short label, e.g. “E · DDQN”."""
    return f'{letter} · {AGENTS_V2[letter]["nombre"]}'


PARTIDA: Dict[str, str] = {
    'preview': (
        'Before the game, each player sees the **6 Pokémon of the opponent** with their open team sheet (items, '
        'abilities and moves, without Stat Points). There are a few seconds to choose **which 4 to bring** and **which '
        '2 lead**: 360 lineups are possible. The plan is decided here: set Trick Room, weather or Tailwind, or counter '
        'the plan of the opponent. In a BO3 this is repeated before each game and can change with what was seen.'
    ),
    'combate': (
        'VGC is played as doubles: **2 Pokémon per side** are on the field and **both players choose at the same '
        'time**, without seeing the other’s choice. Each turn, each of your 2 Pokémon chooses a move and its target, '
        'or switches with one on the bench; one Pokémon per game can Mega Evolve. Then everything resolves by priority '
        'and speed. You win by knocking out all opposing Pokémon; the BO3 goes to whoever wins 2 games.'
    ),
}

POR_DENTRO: Dict[str, str] = {
    'A': 'Input: the list of legal actions sent by Showdown each turn. Output: one action per Pokémon drawn with '
         'uniform probability. It optimizes no objective: key moves such as Protect or Mega Evolution only happen by '
         'chance. In team preview it draws both the four Pokémon and the leads.',
    'B': 'For each active Pokémon, the calculator estimates the expected damage of each attack against each opponent '
         'and the strongest is chosen; status moves get a fixed score. The decisions of Pokémon 1 and Pokémon 2 are '
         'independent. In team preview it evaluates the 15 groups of 4 by type coverage and resistance against the 6 '
         'opposing Pokémon.',
    'C': 'Evaluates action pairs (Pokémon 1 × Pokémon 2), adding expected damage, KOs and tactical utility (Protect '
         'under threat, support moves), and penalizing friendly fire and overkill on a target that already falls. It '
         'plays the best pair of the turn. Its “level” sets how much it knows about the plan of its own team (weather, '
         'Trick Room); in the thesis it is the fixed reference opponent.',
    'D': 'Takes the best candidate pairs of the joint greedy agent and computes their expected value over three '
         'sources of uncertainty: damage and accuracy rolls, the possible sets of the opponent (beliefs from the open '
         'sheet and metagame usage) and its likely replies. It plays the pair with the highest expected value after '
         'one turn (depth-1 search).',
    'E': 'Observation: a vector with both teams (open sheets), field state, HP, turn counters (Trick Room, Tailwind, '
         'weather) and the computed damage of each move. Output: an estimated value for each of the 576 joint orders; '
         'it plays the best legal one. It trains with Double DQN (replay memory and target network) against a '
         'curriculum of opponents (human imitation, random, greedy and expectimax), with the Masked PPO team preview '
         'shared with F kept frozen.',
    'F': 'Shares the observation of E. The network picks the order of Pokémon 1 and, conditioned on it, that of '
         'Pokémon 2; illegal actions are masked before sampling. It trains with PPO (on-policy, GAE advantage and '
         'clipped updates) against the same curriculum as E, and remembers what happened in the previous games of the '
         'BO3 series.',
    'G': 'Runs about 200 simulations per turn with its own combat model (real calculator damage, speed and priority '
         'order, Protect, Fake Out, Tailwind, Trick Room and status). PUCT shares the simulations between promising '
         'moves (with a damage prior) and little-explored ones, and the most visited is played. The opponent is '
         'simulated with a soft damage-weighted policy, and the BO3 series is remembered.',
    'H': 'Reuses the turn model and team preview of G. At the root it builds a table with the best joint moves of both '
         'sides, fills it with simulations and solves it by regret matching (approximate equilibrium) to capture '
         'simultaneous turns. It also detects the archetype of the opponent (Trick Room, weather) and remembers the '
         'BO3 series.',
    'I': 'Starts from the combat architecture of F. It keeps a 10 × 10 MAP-Elites archive indexed by two style traits '
         '(aggressiveness and focus fire). In each iteration it takes an elite, improves it with PPO and stores it if '
         'it beats the one in its target cell. The elite selected in validation is the one evaluated.',
    'J': 'Like I, but each new variant comes 50% from a Gaussian mutation of the weights (exploration) and 50% from a '
         'PPO update (guided improvement). A shared critic network judges all variants.',
    'K': 'Like I, without mutations: all variants come from PPO, and in 50% of the iterations the parent is the elite '
         'closest to an empty or weak cell, to cover the styles missing from the archive.',
}

_FODA_QD: Dict[str, str] = {
    'F': 'The archive brings behavioral diversity: several playing styles instead of one.',
    'O': 'Starting from a stronger agent F lifts all three; some elites may do better against specific archetypes.',
    'D': 'In M-C none beat its control (F with the same steps); the chosen elite may do worse in evaluation than in '
         'validation.',
    'A': 'The order among I, J and K may be statistical noise.',
}

FODA: Dict[str, Dict[str, str]] = {
    'A': {
        'F': 'It is the floor of the scale: no cost and fully known behavior.',
        'O': '—',
        'D': 'Loses the vast majority of games.',
        'A': 'In BO3 and with Mega Evolutions, a weak opponent may hand it games and add noise to the scale.',
    },
    'B': {
        'F': 'Fast and deterministic: a solid, reproducible baseline.',
        'O': '—',
        'D': 'Does not coordinate actions or carry out plans: it does worse with weather or Trick Room teams and stays '
             'below C.',
        'A': '—',
    },
    'C': {
        'F': 'Coordinates its two active Pokémon and clearly beats agent B.',
        'O': 'Its plan-aware version (level 3) is the main candidate for the next experimental stage.',
        'D': 'Without knowing the plan of the team, it pilots weather strategies poorly.',
        'A': '—',
    },
    'D': {
        'F': 'The best heuristic agent in combat (+2.8 points over C in M-C).',
        'O': '—',
        'D': 'Its ceiling is a hand-made one-turn evaluation: it does not reach the search agents.',
        'A': 'The complex plans of M-D (Trick Room, weather) may reduce its edge over C.',
    },
    'E': {
        'F': 'Learns fast and reuses experience from earlier games.',
        'O': 'The learned team preview gives it a larger gain than it gives F.',
        'D': 'Generalizes worse to new own teams, overuses Protect without a plan and stays below F.',
        'A': 'Training with 5 different own teams dilutes what it learns about each.',
    },
    'F': {
        'F': 'The best reinforcement learning agent and the one that generalizes best.',
        'O': 'Learning to pilot own teams with specific plans (Trick Room, weather) with the pool of 5 teams.',
        'D': 'Loses more against Trick Room and rarely stops the plan of the opponent (e.g., Fake Out on the setter).',
        'A': 'Scaling to 5 teams may cost performance compared with its single-team version.',
    },
    'G': {
        'F': 'The strongest agent of all; it pilots any archetype without training.',
        'O': 'Adding its own plan to team preview and to forced switches (weather, terrain).',
        'D': 'Its weakest archetypes are Trick Room and terrain; it is slow (only H takes longer).',
        'A': 'Outside the lab, the ladder clock limits its simulation budget.',
    },
    'H': {
        'F': 'Second-best search agent, above all reinforcement learning agents.',
        'O': 'Using the series memory against Trick Room and its own plan with weather teams.',
        'D': 'Stays below G and needs more computing time.',
        'A': 'Mega Evolutions make the action tree grow and leave the root table sparse.',
    },
    'I': _FODA_QD,
    'J': _FODA_QD,
    'K': _FODA_QD,
}

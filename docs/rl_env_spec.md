# VGC Gen 9 RL Benchmark: Architecture Spec Sheet

| Field | Value |
|-------|--------|
| **Version** | **v1.53** |
| **Status** | **FROZEN / IMMUTABLE** |
| **Target stack** | PyTorch + Gymnasium |
| **Format** | Gen 9 VGC (Regulation M-C, Open Team Sheets) — **Mega Evolution yes; Terastallization no** |
| **Scope of this doc** | Contract for `VGCEnv` / agents / training. |
| **Implementation** | `showdown/rl/` + heuristics + Preview PPO/Nash/QD-PGA §6.i–k — Spec v1.15 |
| **Reading map** | [`SPECS_INDEX.md`](SPECS_INDEX.md) · eval final [`conclusion_eval_protocol.md`](conclusion_eval_protocol.md) |

> **Immutability rule:** Do not silently change Reward / Action / Obs / BD / DDQN / PPO / MCTS / QD / heuristic / **Team Preview** semantics mid-training.
> Any change requires a new version (`v1.16+`) and an explicit changelog entry at the bottom.

---

## 1. Core Architecture

| Item | Contract |
|------|----------|
| Environment | `VGCEnv(gymnasium.Env)` — async wrapper over poke-env |
| Execution | Optimized for multi-env workers; **local heuristic caching**. Observation v1 (`obs_abilities=False`: PPO v1, earlier DDQN): **no `@smogon/calc` calls inside `step()`**. Observation v2.1 (`obs_abilities=True`, v1.33): damage features come from `@smogon/calc` Champions (damage-calc commit `bacbbfc`), **one batched request per observation** through `damage_calc_bridge` (LRU + disk cache), with Python fallback and a 60 s circuit breaker |
| Episodic MDP | **1 Episode = 1 Game (BO1)** |
| Cross-game memory | **None** (BO3 is evaluation/ladder only, not the training MDP) |

### Terminal vs Truncated (Gymnasium)

| Event | `terminated` | `truncated` | `info['trunc_reason']` | \(R_t\) / buffer |
|-------|----------------|-------------|--------------------------|------------------|
| Win / Loss / Tie (normal end) | `True` | `False` | `None` | Per RewardSpec candidate |
| Turn-cap (max turns) | `False` | `True` | `'turn_cap'` | \(R_t=0.0\); **PPO** stores and bootstraps \(V(s')\); **DDQN** must **not** store/bootstrap |
| Crash / harness timeout / L3 desync | `False` | `True` | `'crash'` | \(R_t=0.0\); set `skip_buffer=True`; **neither** PPO nor DDQN stores or bootstraps |

`VGCEnv` **must** expose `info['trunc_reason']` ∈ `{None, 'turn_cap', 'crash'}`.

---

## 2. ActionSpec & Masking

### Structure

- **Multi-agent auto-regressive double slot:** \(\text{Slot 1} \rightarrow \text{Slot 2}\)
- Slot 1 choice updates the legal mask for Slot 2 (e.g. switch conflicts, shared targets).
- **DDQN joint encoding** (see §6.b): \(a = 40\cdot a_1 + a_2 \in \{0,\ldots,1599\}\).
- Slot layout (ActionSpec v2, 40 ids): **0–15** move×target · **16–31** MEGA + move×target (mega is a flag on a move, never on a switch; one per side) · **32–35** switch · **36** pass · **37** tera (reserved/off) · **38–39** reserved.
- Targets are **relative to the slot**: 0/1 = foe a/b (Showdown 1/2), 2 = ally (Showdown −2 for slot 0, −1 for slot 1), 3 = no target (0), or self for `adjacentAllyOrSelf` moves.

### Masking protocol

1. Network outputs raw logits \(\mathbf{z}\) (PPO) or Q-values (DDQN).
2. Invalid-action mask \(M \in \{0,1\}^{|A|}\) (1 = legal).
3. Softmax (PPO) uses:

\[
\mathrm{Softmax}\big(\mathbf{z} + (1 - M)\cdot(-10^{9})\big)
\]

4. DDQN: before \(\arg\max\), set \(Q(s,a)=-\infty\) (or add \((1-M)\cdot(-10^{9})\)) for illegal \(a\).

Source of truth for legality: poke-env / PS `valid_orders` (or equivalent request-derived legal set),
**intersected** with format kill-switches in `showdown/format_rules.py`.

**Regulation M-C — Terastallization:** the mechanic **does not exist** in this format
(Mega Evolution does). ActionSpec **retains** slot id **37** for protocol / layout
parity, but \(M[\mathrm{tera}]=0\) always and agents must never emit
`terastallize` (`TERASTALLIZATION_ENABLED=False`). Obs Tera channels are forced to 0.

Training and inference use the **same** mask: per-slot ids are kept only if their poke-env order is in
`battle.valid_orders[slot]` (pass only when legal, valid targets only, no switch when trapped).

**Consecutive-Protect mask (v1.35; PPO v3 / DDQN v2; off by default).** With `RL_MASK_PROTECT_STREAK=1`
(set from `cfg.mask_protect_streak`), `pe_slot_mask → _filter_protect_streak` removes every move that counts
as Protect (poke-env `Move.is_protect_counter`: Protect, Detect, King's Shield, Wide/Quick Guard, Endure…,
normal and mega ids) when the active Pokémon's `protect_counter ≥ 1` (it used one successfully last turn;
the counter resets on failure or switch). A second consecutive Protect succeeds with probability 1/3. If the
filter would empty the mask, the original is kept. Motivation: against people PPO v2 repeated Protect with
`protect_counter` already in the obs (docs/online_web_partidas.md).

Canonical joint helper (DDQN): `legal_joint_mask(battle) -> (1600,)` with

\[
M_{\mathrm{joint}}(a_1, a_2) = M_1(a_1)\cdot M_2(a_2\mid a_1).
\]

### Fallback protocol (cascaded)

| Level | Trigger | Behavior |
|-------|---------|----------|
| **L1 Mathematical** | Illegal logit / Q before sample | Masking; expected coverage \(>99\%\) |
| **L2 Desync / engine mismatch** | \(a_t \notin \texttt{valid\_orders}\) | Execute `valid_orders[0]`; \(R_t = 0.0\); set `info['skip_buffer'] = True`; increment `illegal_action_fallbacks` |
| **L3 Crash / timeout** | Env/server failure | `truncated=True`, `terminated=False`, \(R_t = 0.0\), `trunc_reason='crash'`, `skip_buffer=True` |
| **Turn-cap** | Episode hits max turns | `truncated=True`, `terminated=False`, \(R_t = 0.0\), `trunc_reason='turn_cap'` (PPO may bootstrap; DDQN drops) |

**L2 buffer rule (mandatory):** Rollout collectors for PPO / DDQN / BDQN **must drop** transitions with `skip_buffer=True`. Do not train on L2 fallbacks. **DDQN:** any `truncated=True` transition **must not** enter replay. **PPO:** store + bootstrap only when `trunc_reason=='turn_cap'`; drop when `trunc_reason=='crash'` (see §6.a / [`ppo_spec.md`](ppo_spec.md)).

---

## 3. ObsSpec v2 (OTS completo + estado, `OBS_DIM` = 6332)

Principle: the network receives **all** information available at decision time in a learnable form
(one-hot / normalized magnitudes) — no hashes, no zeroed segments. Implementation:
`showdown/rl/observation.py` (`obs_layout()` returns the section ranges).

| Section | Dims | Content |
|---------|------|---------|
| Mon blocks (10) | 10 × 522 | Ours: active a, b, bench0, bench1 (bench order = switch action index). Foe: active a, b, then the rest of its 6-mon sheet **in fixed order by species** (v1.22; before: seen first, then by species). **Confirmed not brought** (4 already seen) → block zeroed **in its place**, excluded from matrices. Revealing or excluding a mon no longer moves the other blocks; only a change of actives does (inherent to actives in blocks 0–1). Each block = **OTS 464** (same encoder as Team Preview: base stats of effective/pre-mega form, stat min/max at L50 — exact for ours, SP range [0,32] or the inference range for the foe — types, mega, item, ability, move semantics, identity one-hots) + **state 58**: present/active/fainted/seen, HP, status (+counter), boosts, 13 volatiles, perish, protect counter, first turn, mega evolved, has item, can mega, SP uncertainty per stat (6), history (turns active, last move recency/kind, choice/encore lock, HP lost last turn, times switched in, moves since switch-in, Fake Out usable), P(brought), excluded |
| Our move slots | 8 × 81 | Per available move of our actives, in `available_moves` order (= action move index): availability, PP, power by type, utilities (28), category, accuracy, priority, target class, expected damage vs foe a/b/ally, KO expected / **possible** (best case) / **guaranteed** (worst case) vs foe a/b, effectiveness, last used, locked, priority blocked (Psychic Terrain, Armor Tail/Dazzling/Queenly Majesty, Prankster vs Dark), redirected (Storm Drain / Lightning Rod) |
| Foe move slots | 8 × 43 | Moves on the sheet of foe actives: type, category, power, priority, spread, key utilities, damage / KO / KO possible on our actives, last used, locked |
| Pair matrices | 72 | Ours (4) × foe (6): best damage us→foe and foe→us (fraction of **current** HP) and effective speed relation (Tailwind, Trick Room, paralysis, boosts, Scarf, weather/Unburden abilities) |
| Field | 48 | Weather / terrain one-hot + turns, Trick Room, Tailwind, screens (+ turns), gravity, turn, megas used per side, alive/HP totals, seen foe mons, forced switches, last-turn summary per side (Protect, switch, faint, Fake Out, spread), foe brought set fully known |

Damage model (local Python, no Node in `step()`): L50 formula with stats, STAB, types, ability
immunities, items, boosts, weather, terrain, screens and burn. History comes from the battle protocol
(`showdown/rl/battle_history.py`). Stat inference ranges (`OBS_STAT_INFERENCE=1`) must be enabled in
training **and** inference together. Obs dtype for RL buffers: **`float32`** (replays store float16).

v1 (1024D) is retired: species/types/items were md5 hashes, the belief segment was zeroed for
DDQN/PPO, own stats and foe sheets were absent.

### 3.c Structured encoder (shared per-block weights)

A flat MLP learns separate weights for "the same mon in block 1" and "in block 3". All RL networks
that read an obs (DDQN, PPO, QD-PPO/PGA/PPGA actors and critics; preview PPO, Nash, QD-PGA) start
with `showdown/rl/encoders.py`: the **same** sub-MLP is applied to every block of a group and the
embeddings are concatenated **in order** (position is kept: actions are positional).

| Obs | Groups (shared MLP per group) | Raw | Output |
|-----|-------------------------------|-----|--------|
| Combat (6332) | 10 mons `522→128→64` · 8 own moves `81→64→32` · 8 foe moves `43→64→32` | pairs + field (120) | 1272 |
| Preview (5676) | 12 mons (own + foe) `464→128→64` | pair matrices (108) | 876 |

The torso/heads after the encoder are unchanged (`→512→512` combat, `→256→256` preview).
Parameters: DDQN 4.33M → 1.82M, PPO 3.55M → 1.05M, preview PPO 1.61M → 0.45M, Nash 1.58M → 0.42M.
`RL_OBS_ENCODER=flat` restores the flat MLP (thesis ablation); checkpoints of one architecture do
not load into the other.

### 3.d Symmetry augmentation

Left/right position does not change the mechanics in doubles, and the order of our 2 reserves only
fixes the switch index. The group Z2³ (`showdown/rl/symmetry.py`, 8 commuting involutions) maps an
obs/action to an equivalent one: **σ_o** swap our actives (and slot 1 ↔ slot 2 of the action),
**σ_f** swap foe actives (target 0 ↔ 1 in move and mega ids), **σ_b** swap our reserves
(switch 32 ↔ 33; only when both are present and alive). The permutations are verified against the
obs builder on mirrored battles (`tests/test_rl_symmetry.py`).

| Learner | Use |
|---------|-----|
| DDQN | Each sampled transition: random element on (s, a) and an independent one on (s′, m′). Exact (Q invariant). |
| QD-PGA/PPGA shared critic | Independent random element on s and s′ in the TD update. Exact. |
| PPO / QD-PPO / QD-PGA/PPGA actors | DrAC-style consistency: `sym_coef·(log π(g·a|g·s) − log π(a|s)ᵀ)²` (ᵀ = stop-grad, `sym_coef`=0.1) + value loss on g·s with the same return (PPO). Permuted samples are not used as on-policy data. σ_o only on rows where a1 is neither mega nor switch (then m2 is exactly the unconditional slot-2 mask). |

Logged: `sym_frac_our/foe/bench`, `sym_pi_loss`, `sym_v_loss`. `RL_SYM_AUG=0` disables it (ablation).

With the series-memory block (§3.e) the permutations extend to `OBS_DIM_MEMORY`: the global block is fixed and
σ_f also swaps the memory blocks of foe slots 0 ↔ 1 (`symmetry._extend_perms`).

### 3.e Series memory block (v1.35; PPO v3 / DDQN v2; off by default)

In a BO3 both players keep their teams. With open team sheets, game 1 does not reveal moves or items, but it
does reveal **which 4 the foe brought, who led and how it played**. With `RL_OBS_SERIES_MEMORY=1` (or
`build_observation(..., memory=True)`, set from `cfg.series_memory`), `MEM_DIM = 69` features are appended
after the field block (`OBS_DIM_MEMORY = 6401`; `obs_layout()['memory']`). They are computed by
`showdown/rl/series_memory.py` from the finished games of the current series (`BattleSnapshot.series_memory`,
taken from `battle._series_memory`). Frequencies are averages over previous games, not the last one.

| Range | Feature |
|---|---|
| g0–g2 | Game index one-hot (1, 2, 3) |
| g3–g5 | Our series wins / 2, foe series wins / 2, previous games / 2 |
| g6–g9 | Fraction of games with foe Trick Room, mean first TR turn / 10, same for foe Tailwind |
| g10–g14 | Fraction of games the foe set rain / sun / sand / snow; foe set a terrain |
| g15–g17 | Foe Protect per active mon-turn, foe voluntary switches per turn, foe Fake Out on turn 1 |
| g18–g20 | Mean game length / 20, last game won by us, previous games exist |
| s0–s7 (×6, one per foe block `foe_0…foe_5`, by species) | Memory present; brought (fraction of games); led; fainted when brought; Protect per active turn; active turns per game / 10; Protect on turn 1; damaging-move share |

Without previous games the block is zero except g0 (game 1). The structured encoder (§3.c) passes it as a raw
segment, so only the first trunk layer grows; a warm start from a checkpoint without memory
(`showdown/rl/warm_start.py`) copies all weights and initialises the new input columns to **zero**, so the
expanded network computes exactly what the source did (tested).

### 3.g Field turns and foe plan block (v1.39; BC6, protocol §4.37; off by default)

- **Field turns (`obs_field_turns`, `RL_OBS_FIELD_TURNS`).** `field_from_pe` always fills new snapshot fields
  `weather_left`, `terrain_left`, `trick_room_left`, `our_tailwind_left`, `opp_tailwind_left` = duration − (turn −
  start), with duration 5 (weather, terrain, trick room) or 4 (tailwind). Extenders (Damp Rock, Terrain Extender…) are
  not modelled. Field-block indices 5, 11, 13, 15, 17 read them only when the checkpoint asks; the old `*_turns`
  fields (read by MCTS) are untouched. Before v1.39 those 5 inputs were always 0 in live games.
- **Foe plan block (`obs_foe_plan`, `RL_OBS_FOE_PLAN`, `PLAN_DIM` = 11, appended last, after memory).** From the
  foe's open sheet and the game log (`FieldSnapshot.foe_plan_events`), `showdown/rl/foe_plan_obs.py`: plan class (5:
  none / weather / trick room / tailwind / terrain, `foe_pool._plan_class`), plan field active (1), per foe slot: the
  active carries the setter and the field is off (2), already tried this game (1), turn = 1 / turn = 2 (2). σ_f swaps
  the two slot features.
- **Warm start.** New plan columns enter the first layer at 0; the 5 turn columns are zeroed on load
  (`warm_start.zero_field_turn_columns`), so the network starts computing what the source checkpoint computed.
- Both flags live in the checkpoint config; players and `policy_diag` read them per checkpoint.

### 3.h Combat names block (v1.50; protocol §4.53; off by default)

The battle observation encodes each Pokémon with the Reg M-C vocabulary (104 species, 75 items, 89 abilities). Any other
name falls in the "unknown" column, so Heatran, Latias or Choice Specs are told apart only by their stats, types and moves.

- **Option.** `combat_vocab='md2'` in `PPOConfig` / `DDQNConfig` (`--combat-vocab md2`, `RL_COMBAT_VOCAB`). Default `'mc'`:
  observation, networks and checkpoints unchanged. Independent of `PREVIEW_VOCAB`.
- **Block.** `NAMES_DIM` = 40 integers, always last: 10 Pokémon (same order as the blocks) × 4 (species, item, ability,
  Mega ability). Each value is the index of a name that `md2` has and M-C lacks: 200 species, 103 items, 139 abilities;
  0 = nothing new. Cosmetic forms take the index of their base form.
- **Encoder.** The indices look up tables (`encoder.name_emb`) whose rows are added to the output of the first layer of the
  shared Pokémon sub-MLP. This is the same as giving each name its own input column (tested), without growing the
  observation, the rollout buffer or the replay by thousands of columns. Row 0 is always zero.
- **Warm start.** Tables start at zero, so the expanded network computes exactly what the source checkpoint computed.
- **Symmetry and foe-bench dropout** move or clear the names together with their Pokémon.
- **Not supported:** flat encoder (`RL_OBS_ENCODER=flat`) and the BC's `plan_obs`; both raise an error.
- Players, `policy_diag` and the BC rival read the option from each checkpoint, so M-C and `md2` models can share a process.

Two related points about warm starts and symmetry:

- `--obs-field-turns 1 --init-from X` zeroes the five turn columns only if X was trained without live turns. Before v1.50 it
  always did, which would have erased what BCMD learned. No finished run was affected: all started from checkpoints without
  turns.
- PPO applies the symmetry term only for the sizes in `symmetry.trainable_dim`. Observations with the foe plan block (§3.g)
  are not in that list, so BC6 and BC6P trained without it (see protocol §5.39, annex).

### 3.f Series mode BO3 (v1.35; off by default)

`PokeEnvBattleBackend(series=True)` or `RL_SERIES_BO3=1`: each episode is still one game (reward unchanged),
but games are grouped into best-of-3 series against the same foe kind and the same team pair. The backend
attaches the memory of previous games to each new battle, records each finished game (`GameRecord` from
`battle._replay_data`), defers an opponent change requested mid-series until the series ends (the vec-env
runner reports the real opponent), and breaks the series if a game is aborted. `info['engine']['series']`
gives the game index and score; trainers log `wr_partida_1/2/3`, `wr_series`, `n_series`
(`train_metrics.SERIES`). With `PREVIEW_SERIES_CONDITION=1` the frozen preview sees, in games 2–3, only the foe
Pokémon brought in previous games (`FrozenPreviewPolicy.teampreview(battle, foe_keep=...)`; the rest are padded
as unknown) — a no-retraining test (protocol §4.16), off by default.

---

## 4. RewardSpec (Dual-Candidate Architecture)

### Candidate 1 — Sparse (MCTS / Self-Play evaluation / QD fitness)

\[
R_t =
\begin{cases}
+1.0 & \text{terminal win} \\
-1.0 & \text{terminal loss} \\
0.0 & \text{tie or non-terminal turn}
\end{cases}
\]

- **Tie penalty:** strictly \(0.0\) (preserve zero-sum bounds for Nash / MCTS).

### Candidate 2 — Dense soft (PPO / DDQN / BDQN / bootstrap)

\[
R_t =
1.0\,\Delta\mathrm{Win}
- 1.0\,\Delta\mathrm{Loss}
+ 0.15\,\Delta\mathrm{Faints}_{\mathrm{opp}}
- 0.15\,\Delta\mathrm{Faints}_{\mathrm{self}}
+ 0.05\,\Delta\mathrm{HP\%}_{\mathrm{opp\_total}}
\]

| Rule | Contract |
|------|----------|
| \(\Delta\mathrm{HP\%}_{\mathrm{opp\_total}}\) | Entire **4-mon** opposing team |
| Residual damage | Sandstorm, Poison, Burn, Life Orb on foe, etc. **DO** count toward HP% / faint deltas |
| Substitute | Damage to Substitute **does not** count toward HP%; no magic bonus for breaking Sub |
| Tie (terminal) | \(R_t = -0.25\) (anti-stall heuristic for Candidate 2 only) |
| Training clip | \(R_t \in [-1.30, +1.40]\) — clipping threshold derived from formula extremes; not a physical law |

### Episodic framing

- Train / credit assignment: **one game**.
- BO3: out of scope for this MDP (may be used later for ladder eval only).

---

## 5. BDSpec (Behavioral Descriptors for QD)

| Item | Contract |
|------|----------|
| Archive entry filter | Episode length \(\ge 4\) turns |
| BD₁ | **Aggressiveness vs setup ratio** (style proxy; **not** quality): \(\dfrac{\text{Offensive actions}}{\text{Offensive} + \text{Status/Protect/Setup}}\) |
| BD₂ | **Focus fire rate (default since v1.34):** of the turns where both actives use a single-target attack on the foe side, the fraction where both target the same foe (spread moves and status moves do not count; 0.5 if no such turn). The original **hard switch rate** \(\dfrac{\text{Hard switches}}{\text{Total turns}}\) stays available with `RL_BD2=switch`. |

**Hard switch (original BD₂, `RL_BD2=switch`) includes only:** explicit neural `SWITCH` actions.

**Hard switch excludes:**

- Faint replacements
- Forced switches (Roar / Whirlwind / etc.)
- Pivot moves (U-turn, Volt Switch, …) — these count under **BD₁ offensive** when applicable

BD values clipped / normalized to \([0, 1]\).

---

## 6. Algorithmic Matrix

| Algorithm | Active RewardSpec | Architecture / Masking | BDSpec |
|-----------|-------------------|------------------------|--------|
| **1. Masked PPO** | Cand. 2 → Cand. 1 | Auto-regressive Slot1→Slot2 + IAM. **Main policy path** | Off (telemetry only) |
| **2. DDQN (joint)** | Cand. 2 | Joint \(Q(s,(a_1,a_2))\), 1600 outs; Double target; soft \(\tau\); \(Q_{\mathrm{illegal}}=-\infty\). **Main value-based path** | Off |
| 2b. BDQN | Cand. 2 | Branching DQN (**ablation / experimental**); \(Q(s,a_{\mathrm{invalid}})=-\infty\) | Off |
| 2c. IQL | Cand. 2 | Two independent \(Q_i(s,a_i)\) — **ablation only** (breaks coordination) | Off |
| **3. MCTS + PUCT** | Cand. 1 | Joint legal edges; single-agent open-loop PUCT; S2 sim. **Main open-loop planning path** | Off |
| **4. MCTS–PUCT/Nash** | Cand. 1 | SM-MCTS B1: PUCT over cells + Nash backup; Top‑K. **Simultaneous planning path** | Off |
| **5. QD-PPO** | Cand. 2 (PPO) / Cand. 1 (fitness \(U\)) | AR IAM + Grid MAP-Elites. **QD policy path** | **ACTIVE** |
| **6. QD-PGA-MAP-Elites** | Cand. 2 (actor) / Cand. 1 (fitness) | AR IAM + PGA hybrid (mut / PG) + shared \(V_\phi\). **QD PGA path** | **ACTIVE** |
| **7. QD-PPGA** | Cand. 2 (actor) / Cand. 1 (fitness) | AR IAM + proximal-only PPO + shared \(V_\phi\) + arborescence. **QD PPGA path** | **ACTIVE** |
| **H. Heuristic baselines** | N/A (no \(R_t\)) | `random` → `greedy_solo` → `greedy_joint` → `expectimax_bayesian`. **Fixed eval / curriculum foes** | Off |
| **P. Team Preview Masked PPO** | Cand. **1** (terminal) | Flat-360 IAM; obs OTS v2 (5676D); \(\pi_c=\)`greedy_joint` frozen. **Preview-only MDP** | Off |

**Note:** Learned: §6.a/§6.b. Planning: §6.c/§6.d. QD: §6.e–g. Heuristics: §6.h. Preview PPO: §6.i. Preview Nash: §6.j. Preview QD-PGA: §6.k. IQL / BDQN = ablations only.

---

## 6.k TeamPreviewQDPGASpec — v1.13

Exclusive **Team Preview** QD-PGA-MAP-Elites (policy archive). Not combat.

> **Exclusive coding / thesis spec:** [`docs/team_preview_qd_pga_spec.md`](team_preview_qd_pga_spec.md) **v1.1**.

| Item | Contract |
|------|----------|
| MDP | Same bandit as §6.i: Flat-360 IAM, obs OTS v2, Cand. **1**, \(\pi_c=\)`greedy_joint` |
| Archive | Grid \(10\times10\); **actor-only** elites; deploy \(\pi^\star=\arg\max f\) |
| BD | Preview-only \(b\in[0,1]^2\): speed-control bias \(b_1\), offense/support \(b_2\) (OTS flags) |
| Fitness | Mean Cand. 1 over \(G=20\), \(g_{\min}=10\); mosaic 25/25/50 preview baselines |
| Variation | \(p_{\mathrm{mut}}=0.5\), \(\sigma=0.02\); else PPO-clip \(K=2\) + shared \(V_\phi\) (OTS v2) |
| Budget | \(B_{\mathrm{boot}}=4096\), \(T_{\mathrm{emit}}=128\), \(n_{\mathrm{emit}}=4\), \(N_{\mathrm{outer}}=256\) (episodes) |
| Code | `showdown/rl/team_preview_qd_pga/` (+ shared `team_preview_{env,obs,action}.py`) |
| Eval | 200 BO1; argmax masked |

---

## 6.j TeamPreviewNashSpec — v1.12

Exclusive **Team Preview** Payoff Nash (Value Net + LP). Not combat.

> **Exclusive coding / thesis spec:** [`docs/team_preview_nash_spec.md`](team_preview_nash_spec.md) **v1.1**.

| Item | Contract |
|------|----------|
| Meta-game | Simultaneous zero-sum (Cand. 1 scale): \(A=2\hat M-1\), \(\hat M\in[0,1]^{360\times360}\) |
| Action / Obs | **Reuse** Flat-360 Lehmer + obs OTS v2 (same as §6.i) |
| \(V_\theta\) | Low-rank: trunk MLP → \(\Phi_{\mathrm{row/col}}(h,e_a)\); \(d_a{=}32\), \(d_{\mathrm{lat}}{=}64\) |
| Solver | **LP HiGHS** primary; Fictitious Play fallback; row-mean softmax last resort |
| Train | Uniform \((i,j)\) pairs; labels \(r\in\{0,0.5,1\}\); BCE/MSE; \(\pi_c=\)`greedy_joint` frozen |
| Self-play preview / Nash-on-policy sample | **Off** in v1.0 |
| Infer | In-game \(a\sim p^\star\); eval \(\arg\max p^\star\); **no** temperature on \(p^\star\) |
| Train sizes | \(N_{\mathrm{prod}}=2048\), \(N_{\mathrm{smoke}}=64\), \(B=128\), \(K=4\) |
| Code | `showdown/rl/team_preview_nash/` (+ shared `team_preview_{env,obs,action}.py`) |
| Eval | 200 BO1 vs preview baselines; metrics \(v^\star\), \(H(p^\star)\), support size |

---

## 6.i TeamPreviewMaskedPPOSpec — v1.11

Exclusive **Team Preview** agent (not combat `/team 1234`).

> **Exclusive coding / thesis spec:** [`docs/team_preview_masked_ppo_spec.md`](team_preview_masked_ppo_spec.md) **v1.1**.

| Item | Contract |
|------|----------|
| MDP | Contextual bandit \(T=1\): preview → BO1 with frozen combat |
| Action | Discrete \(a\in\{0,\ldots,359\}=P(6,4)\); Lehmer bijection; Showdown 1-based `/team` |
| IAM | Softmax masked; full roster ⇒ \(M=\mathbf{1}_{360}\) (parity + pool\(<6\)) |
| Obs | OTS v2, `OBS_DIM`=5676: full own sheet (exact stats), public foe sheet (stat ranges, no SP), mega form, item, ability, moves, identity one-hots; damage us→foe / foe→us and speed matrices once, **only in `reset()`**; foe in canonical order |
| Reward | Cand. **1**: \(+1/-1/0\) (no \(\Delta\)HP) |
| \(\pi_c\) | **`greedy_joint`** combat (not greedy preview tipado) |
| Train | \(N_{\mathrm{prod}}=2048\), \(N_{\mathrm{smoke}}=64\), \(B=128\), \(K=4\), \(\gamma=\lambda=1\), \(c_e=0.02\) |
| Code | `showdown/rl/team_preview_ppo/`, `team_preview_env.py`, `team_preview_obs.py`, `team_preview_action.py` |
| Eval | 200 BO1 vs random / greedy / expectimax **preview** baselines |

Combat Masked PPO ([`ppo_spec.md`](ppo_spec.md)) remains independent (preview out of that MDP).
Sibling payoff-matrix agent: §6.j.

---

## 6.h HeuristicBaselinesSpec — v1.9

Contract for the **non-learned** reference ladder used in curriculum, mosaic, offline WR suite, and robust E2E.

> **Umbrella / glossary:** [`docs/heuristic_agents_spec.md`](heuristic_agents_spec.md) **v1.1**.
> **Exclusive coding specs (SoT per agent):**
> [`random_spec.md`](random_spec.md) ·
> [`greedy_solo_spec.md`](greedy_solo_spec.md) ·
> [`greedy_joint_spec.md`](greedy_joint_spec.md) ·
> [`expectimax_bayesian_spec.md`](expectimax_bayesian_spec.md)
> (heuristics **v1.3** dual-audience: [`random`](random_spec.md) / [`greedy_solo`](greedy_solo_spec.md) / [`greedy_joint`](greedy_joint_spec.md) / [`expectimax_bayesian`](expectimax_bayesian_spec.md); Reg M-C Tera **off**. Preview RL: PPO/Nash/QD-PGA specs **v1.1**).

| Id | Role | Exclusive spec | Code root |
|----|------|----------------|-----------|
| `random` | Stochastic legal floor | §6.h.1 [`random_spec`](random_spec.md) | `showdown/battle_bots/random/` |
| `greedy_solo` | Factored max-damage \(T=1\) | §6.h.2 [`greedy_solo_spec`](greedy_solo_spec.md) | `showdown/battle_bots/greedy_solo/` |
| `greedy_joint` | Joint \(A_1\times A_2\) \(T=1\) (main heuristic foe) | §6.h.3 [`greedy_joint_spec`](greedy_joint_spec.md) | `showdown/battle_bots/greedy_joint/` |
| `expectimax_bayesian` | Anytime Bayesian 1-ply Top-K×Top-K, Joint-anchored | §6.h.4 [`expectimax_bayesian_spec`](expectimax_bayesian_spec.md) | `showdown/battle_bots/expectimax_bayesian/` |

| Item | Contract |
|------|----------|
| Learning | **None** (no `.pt`, no gradients) |
| RL RewardSpec | **Not** optimized; harness may telemeter \(R_t\) only |
| Offline suite | ≥ `random`, `greedy_joint`, `expectimax_bayesian`; **200 BO1** each (§7) |
| Expectimax default coverage | **75%** (`topk_per_side=7`, `deadline_ms=1600`) — see exclusive spec |
| Forbidden | Using live Expectimax \(V(s)\) as Ng \(\Phi(s)\) inside \(R_t\) (also §8) |

---

## 6.g QD-PPGASpec — v1.8

Contract for **proximal arborescence** quality–diversity. Implementation: `showdown/rl/qd_ppga/`.

> **Exclusive coding spec:** [`docs/qd_ppga_spec.md`](qd_ppga_spec.md) **v1.2** (ES, dual-audience).

| Item | Contract |
|------|----------|
| Archive | Grid \(10\times 10\); **actor-only**; shared critic \(V_\phi\) |
| Variation | **\(p_{\mathrm{mut}}=0\)**; PPO-clip \(K=4\), \(T_{\mathrm{emit}}=2048\); Cand. **2** |
| Parents | Arborescence \(\alpha=0.5\) (uniform vs frontier \(c^\star\)) |
| Critic | Off-policy 1-step TD(0) Huber; replay 200k |
| Fitness \(U=f\) | Cand. **1**; \(G=20\); insert iff \(g\ge 10\) |
| Budget | \(T=10^6\) env steps; \(N_{\mathrm{outer}}=109\); serial |
| Deploy | \(\pi^\star=\arg\max f\); Coverage + QD-score + WR(\(\pi^\star\)) |

---

## 6.f QD-PGA-MAP-ElitesSpec — v1.7

Contract for **PGA-assisted** quality–diversity. Implementation: `showdown/rl/qd_pga/`.

> **Exclusive coding spec:** [`docs/qd_pga_map_elites_spec.md`](qd_pga_map_elites_spec.md) **v1.2** (ES, dual-audience).

| Item | Contract |
|------|----------|
| Archive | Grid \(10\times 10\); **actor-only** elites; shared critic \(V_\phi\) |
| Variation | Hybrid \(p_{\mathrm{mut}}=0.5\): Gaussian \(\sigma=0.02\) **or** PPO-clip \(K=2\), \(T_{\mathrm{emit}}=1024\) |
| Critic | Off-policy 1-step TD(0) Huber; replay 200k; mut **≠** replay |
| Fitness \(U=f\) | Cand. **1**; \(G=20\); insert iff \(g\ge 10\) |
| Budget | \(T=10^6\) **env steps**; \(N_{\mathrm{outer}}=219\); serial |
| Deploy | \(\pi^\star=\arg\max f\); Coverage + QD-score + WR(\(\pi^\star\)) |

---

## 6.e QD-PPOSpec (Grid MAP-Elites + Masked PPO) — v1.6

Contract for **quality–diversity** policy search. Implementation: `showdown/rl/qd_ppo/`.

> **Exclusive coding spec:** [`docs/qd_ppo_spec.md`](qd_ppo_spec.md) **v1.2** (ES, dual-audience).

| Item | Contract |
|------|----------|
| Archive | Grid \(10\times 10\) over BDSpec; full actor–critic elite / cell |
| Variation | Masked PPO only (IAM); Cand. **2**; mosaic foes 25/25/50 |
| Fitness \(U=f\) | Cand. **1**; \(G=20\); insert iff \(g\ge 10\) eligible |
| Budget | \(T_{\mathrm{total}}=10^6\) incl. \(B_{\mathrm{boot}}=10^5\); serial emitter |
| Deploy | \(\pi^\star=\arg\max f\); report Coverage + QD-score + WR(\(\pi^\star\)) |

---

## 6.d MCTS–PUCT/NashSpec (SM-MCTS B1) — v1.5

Contract for **simultaneous-move** deep search. Implementation: `showdown/rl/mcts_puct_nash/`.

> **Exclusive coding spec:** [`docs/mcts_puct_nash_spec.md`](mcts_puct_nash_spec.md) **v1.2** (ES, dual-audience).

| Item | Contract |
|------|----------|
| Edges | Matrix cells \((a_i,b_j)\) Top‑K×Top‑K (\(K=16\)) |
| Selection | PUCT on cells; \(c=1.5\); uniform prior on cells |
| Backup | Online \(\hat A\); Fictitious Play → \(v^\star\) up the tree |
| \(N_{\mathrm{sim}}\) | `50` (smoke 8); \(T_{\mathrm{fp}}\) 200 internal / 500 root |
| Play | \(\arg\max_i\sigma^\star_{\mathrm{root}}\) |
| Simulator | Reuse S2 + `greedy_joint_snapshot` from §6.c |

---

## 6.c MCTS+PUCTSpec (Standard) — v1.4

Contract for the **main planning** agent. Implementation: `showdown/rl/mcts_puct/`.

> **Exclusive coding spec:** [`docs/mcts_puct_spec.md`](mcts_puct_spec.md) **v1.2** (ES, dual-audience).

| Item | Contract |
|------|----------|
| Reward | Candidate 1 only (\(+/-\,1\), tie \(0\)) |
| Tree | Single-agent open-loop; sample \(a_{\mathrm{opp}}\sim U(L_{\mathrm{opp}})\) |
| Edges | Joint legal \(a\in\{0..575\}\) |
| Simulator | S2 `BattleSnapshot` + local heuristic; S1 = fidelity ablation |
| Prior | Uniform legal (neural → v1.1) |
| Rollout | `greedy_joint_snapshot` both sides to terminal / turn 40 |
| PUCT | \(c_{\mathrm{puct}}=1.5\), \(N_{\mathrm{sim}}=200\) (smoke 16) |
| Played action | \(\arg\max N\) (not rollout policy) |

---

## 6.a MaskedPPOSpec (Auto-regressive) — v1.3

Contract for the **main policy-gradient** agent. Implementation: `showdown/rl/ppo/` + `battle_bots/ppo`.

> **Exclusive coding spec:** [`docs/ppo_spec.md`](ppo_spec.md) **v1.3** is the Masked-PPO-only
> document used for implementation. Keep it in sync with this section.

### MDP delimitation

| Item | Contract |
|------|----------|
| Interaction loop | **Combat only.** One env `step` = one Showdown turn with \((a_1,a_2)\). |
| Action space | `MultiDiscrete([40, 40])` — Slot1 then Slot2 (ActionSpec v2). |
| Team Preview | **Outside** the MDP. `/team 1234`. WR conditional on this preview. |
| Belief in obs | 256D = **zeros / flat priors** (same as DDQN v1.2). |
| Self-play | **In scope** after heuristic bootstrap (uniform pool; see exclusive spec). |

### Policy & masking

| Item | Contract |
|------|----------|
| Factorization | \(\pi(a_1,a_2\mid s)=\pi^{(1)}(a_1\mid s)\,\pi^{(2)}(a_2\mid s,a_1)\) |
| Slot2 conditioning | Concat shared features with \(\mathrm{onehot}(a_1)\in\mathbb{R}^{40}\) |
| IAM | \(\mathrm{Softmax}(\mathbf{z}+(1-M)\cdot(-10^{9}))\); same path at collect and train |
| Mask API | `action_masks(slot1_action_id=...)` from **`valid_orders`** |
| Entropy | \(H[\pi^{(1)}]+H[\pi^{(2)}\mid a_1]\) with trajectory \(a_1\) |
| Value clip | **Off** |
| Truncation | `trunc_reason`: `'turn_cap'` → buffer + \(V(s')\); `'crash'` → `skip_buffer`, drop |

### Training outline

| Item | Contract |
|------|----------|
| Algorithm | Clipped PPO + GAE-\(\lambda\); \(\gamma=0.95\), \(\lambda=0.95\), \(\varepsilon_{\mathrm{clip}}=0.2\) |
| BC | Primary warm-start; full fine-tune; post-BC LR \(10^{-4}\) |
| Heuristic \(\Omega\) | Same expand-\(\Omega\) defaults as DDQN (Cand. 2) |
| Self-play pool | Last \(K=10\) checkpoints ∪ `best_vs_greedy_joint` (never evicted); **uniform** \(P(o_i)\) |
| Player class | `ValidatedPPOPlayer` |

Full hyperparams, modules, acceptance tests: [`ppo_spec.md`](ppo_spec.md) v1.3.

---

## 6.b DDQNSpec (Joint Double DQN) — v1.2

Contract for the **main value-based** agent. Implementation target: `showdown/rl/ddqn/`. Do not start mid-run changes without a version bump.

> **Exclusive coding spec:** [`docs/ddqn_spec.md`](ddqn_spec.md) **v1.3** is the DDQN-only
> document used for implementation. Keep it in sync with this section.

### MDP delimitation

| Item | Contract |
|------|----------|
| Interaction loop | **Combat only** (moves / switches on the active matrix). One env `step` = one Showdown turn with joint action \((a_1,a_2)\). |
| Team Preview | **Outside** the combat MDP (not a learnable combat action). **Frozen family preview** via `showdown/rl/frozen_preview.py`: DDQN/PPO→`team_preview_ppo`, MCTS*→`team_preview_nash`, QD*→`team_preview_qd_pga`. Train (live) and eval use the **same** frozen preview. Fallback `/team 1234` if checkpoint missing. Reported WR is **conditional** on that preview. |
| OTS / harness | `ValidatedDDQNPlayer` (poke-env + `ValidatedBattleMixin`): protocol sync + `accept_open_team_sheet=True`. OTS does **not** imply a refined belief encoder in v1.2. |
| Belief in obs | ObsSpec v2: foe stat ranges from OTS (+ optional inference ranges); no zeroed segment. |

### Action encoding & masking

| Item | Contract |
|------|----------|
| Joint id | \(a = 40\cdot a_1 + a_2 \in \{0,\ldots,1599\}\), \(a_1,a_2\in\{0,\ldots,39\}\) |
| Slot layout | Slot layout (ActionSpec v2, 40 ids): **0–15** move×target · **16–31** MEGA + move×target (mega is a flag on a move, never on a switch; one per side) · **32–35** switch · **36** pass · **37** tera (reserved/off) · **38–39** reserved |
| Mega / Tera | Ids **16–31** (mega + move) when `can_mega` / `valid_orders` allow; the agent learns when and with which move. Id **37** (tera) is **always illegal** under Reg M-C (`format_rules.allow_tera` → false). Decode still recognizes the id for parity but never sets `terastallize=True`. |
| Mask API | `legal_joint_mask(battle) -> shape (1600,) dtype float32/bool`, from **`valid_orders`**. Also expose conditioned `action_masks(slot1_action_id=None) -> (M1, M2)`. |
| Illegal Q | Before \(\arg\max\) / \(\varepsilon\)-greedy: \(Q(s,a_{\mathrm{illegal}})=-\infty\) (equiv. \(-10^{9}\) addend). |
| Exploration | \(\varepsilon\)-greedy **uniform over legal** actions only. Never sample \(M=0\). |

### Double DQN target

Online parameters \(\theta\), target \(\theta^-\), legal set \(L(s')\):

\[
y =
\begin{cases}
r_t & \text{if } \texttt{terminated} \\
r_t + \gamma\, Q_{\theta^-}\big(s',\, \arg\max_{a \in L(s')} Q_{\theta}(s', a)\big) & \text{otherwise}
\end{cases}
\]

- \(r_t\): reward returned by `VGCEnv.step` for transition \((s_t,a_t)\to s'\).
- **Must not** use \(\max_{a'} Q_{\theta^-}(s',a')\) (classic DQN; overestimation).
- Transitions with `truncated=True` or `skip_buffer=True` **never** enter replay and are not bootstrapped.

### Network

| Item | Contract |
|------|----------|
| Framework | PyTorch (`torch >= 2.0.0`), dependency file **`requirements-rl.txt`** (or install extra `[rl]`). Heuristic bots must run without this extra. |
| Topology | Structured encoder (§3.c) \(6332 \to 1272\), then MLP: \(1272 \xrightarrow{\mathrm{ReLU}} 512 \xrightarrow{\mathrm{ReLU}} 512 \xrightarrow{\mathrm{Linear}} 1600\) (`RL_OBS_ENCODER=flat`: \(6332\to512\to512\to1600\)) |
| Dueling / Noisy / Rainbow | **Off** in v1.2 |
| Device default | **CPU** (GPU optional; document in train CLI) |
| Seed | Collector / env seed **must** be CLI-documented and logged |

### Frozen hyperparameters

| Parameter | Value |
|-----------|--------|
| \(\gamma\) | `0.95` |
| Optimizer | Adam |
| Learning rate | `3e-4` |
| Soft update \(\tau\) | `0.005` **every gradient step**: \(\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-\) |
| Batch size | `256` |
| Replay capacity | `200_000` |
| Warmup | `5_000` env steps; **uniform over legal** actions only |
| Train frequency | `1` gradient step per `4` env steps |
| Loss | Huber \(\delta = 1.0\) |
| Grad clip | `max_norm = 10` |
| \(\varepsilon\) schedule | `1.0 → 0.05` linear over first `500_000` env steps; eval / curriculum gate: \(\varepsilon = 0\) |
| Replay tuple | `(s_t, a_joint, r_t, s', terminated, m_next)` with obs `float32`; `a_joint ∈ {0..575}`; `m_next` legal mask at \(s'` (or recomputed equivalently) |
| Max turns / ep | `40` (same as `VGCEnv` default); truncate ≠ loss |

### Integration, curriculum, evaluation

| Item | Contract |
|------|----------|
| Code layout | `showdown/rl/ddqn/{network,replay,agent,train,player}.py` |
| CLI | `python -m showdown.rl.ddqn.train` |
| Player class | `ValidatedDDQNPlayer` as **player A** in validated harness (sync + OTS) |
| Curriculum opponents | `random` → `greedy_solo` → `greedy_joint` → **stop**. **No self-play in v1.2.** |
| Phase gate | Every **10_000** env steps: run **100** BO1 eval games vs **current-phase opponent**, \(\varepsilon=0\). Advance if \(WR \ge 0.60\). Ties count as non-wins: \(WR = wins / n\). |
| Force advance | If gate not met, advance at **500_000** env steps in the phase anyway. |
| Checkpoint | **Best** = highest WR vs **`greedy_joint`** (dedicated eval, \(\varepsilon=0\)). |
| Offline report suite | Vs `random`, `greedy_joint`, `expectimax_bayesian`; **200 BO1** each; \(\varepsilon=0\); same `/team 1234` preview. |

### Acceptance tests (mandatory)

1. **Double update:** mock \(Q_\theta\) / \(Q_{\theta^-}\) proves \(a^*\) is chosen by the **online** net.
2. **`skip_buffer=True`** never increases `len(replay)`.
3. **Encode/decode** joint \(a \leftrightarrow (a_1,a_2)\) is idempotent on \(\{0,\ldots,575\}\).

### DDQN non-goals (v1.2)

- PER, n-step returns, full Rainbow / C51 / QR-DQN.
- Team Preview inside \(s_t\) / joint \(Q\).
- Training on L2 fallbacks or truncated transitions.
- DDQN \(Q(s)\) as Ng potential \(\Phi(s)\) inside \(R_t\).
- Self-play / IQL as the reported main agent.

### References (DDQNSpec)

- Huang, S., & Ontañón, S. (2022). A closer look at invalid action masking in policy gradient algorithms. *Proceedings of the International Florida Artificial Intelligence Research Society Conference, 35*. https://doi.org/10.32473/flairs.v35i.130584
- Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533. https://doi.org/10.1038/nature14236
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with Double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence, 30*(1). https://doi.org/10.1609/aaai.v30i1.10295

---

## 7. Curriculum & Telemetry

### Curriculum pipeline

1. **Behavioral Cloning (BC):** Replays from internal `expectimax_bayesian` / `greedy_joint` (and optionally filtered valid human matches). **No Smogon ELO dependency.** Prefer games that completed cleanly (`sync_ok`, no timeout/reject) when sourced from the robust harness. (Primary for PPO — see §6.a; optional for DDQN.)
2. **PPO / DDQN bootstrap:** Train vs heuristic bots with **Reward Candidate 2**. DDQN phases: §6.b. PPO expand-\(\Omega\): §6.a / [`ppo_spec.md`](ppo_spec.md).
3. **Self-play:** Progressive decay toward **Candidate 1** (**PPO path** — uniform pool \(K=10\)∪best; **out of scope for DDQN v1.2**).

### Self-play symmetry

- \(R_t\) is always computed from the **`player_id` of the current step**.
- Opponent perspective: \(R_{P2} = -R_{P1}\) under the same sparse/dense definition for that training phase.

### Anti-hack telemetry (TensorBoard / W&B)

| Metric | Meaning |
|--------|---------|
| `useless_switches` | A→B→A ping-pong hard switches |
| `protect_spam` | \>2 consecutive Protect attempts |
| `illegal_action_fallbacks` | Rate of L2 fallback hits |
| `mean_game_length` | Early stall / collapse warning |
| `mean_q` / `mean_target` / `td_error` | DDQN value stability (telemetry only) |
| `eps` | Current exploration rate (DDQN) |
| `approx_kl` / `clip_fraction` / `entropy_slot*` | PPO stability (telemetry only; §6.a) |

These metrics **must not** enter \(R_t\).

### Evaluation suite (mandatory)

Fixed opponents for reported WR (not only self-play): at least `random`, `greedy_joint`, `expectimax_bayesian` (or frozen checkpoints) — semantics in §6.h / [`heuristic_agents_spec.md`](heuristic_agents_spec.md). QD fitness uses Candidate 1 against a fixed eval suite / archive protocol. DDQN / Masked PPO offline volume: **200 BO1** per opponent (§6.a / §6.b).

---

## 7.b De entrenamiento a Conclusión: pipelines completos

Un agente de **combate** y un agente de **Team Preview** resuelven decisiones
distintas. Preview observa los seis Pokémon de cada roster, elige cuatro y su
orden; después termina. El agente de combate recibe la partida ya iniciada y
elige movimientos/switches turno a turno. No comparten necesariamente red,
observación, reward ni checkpoint.

### Composición familiar canónica

| Familia de combate | Team Preview en Conclusión | Pipeline resultante |
|---|---|---|
| DDQN | `team_preview_ppo` | PPO-preview → DDQN |
| Masked PPO | `team_preview_ppo` | PPO-preview → PPO |
| MCTS + PUCT | `team_preview_nash` | Nash-preview → MCTS |
| MCTS–PUCT/Nash | `team_preview_nash` | Nash-preview → MCTS–Nash |
| QD-PPO | `team_preview_qd_pga` | QD-PGA-preview → QD-PPO |
| QD-PGA | `team_preview_qd_pga` | QD-PGA-preview → QD-PGA |
| QD-PPGA | `team_preview_qd_pga` | QD-PGA-preview → QD-PPGA |

Esta tabla es la familia por defecto de
`showdown/inference_sim/conclusion_eval/pipelines.py`. El registro congelado
`logs/conclusion_eval/pipelines.json` es la fuente efectiva de una corrida.
No sustituir un preview por otro a mitad de evaluación.

### Training e inferencia no son lo mismo

| Momento | Componentes activos | Mutabilidad |
|---|---|---|
| Training de combate | `VGCEnv`, collector, oponentes y DDQN/PPO/QD | Cambian pesos/replay/archivo según algoritmo |
| Training de preview | Bandit preview (obs OTS v2) y combat policy \(\pi_c\) congelada | Cambia solo el agente de preview |
| Inferencia completa | Preview checkpoint seguido por combat player | Todo congelado; sin gradientes ni replay |
| MCTS en inferencia | Árbol S2 por turno | Cambia el árbol efímero, nunca pesos |
| Conclusión | 11 pipelines, snapshot y checkpoints fijados | Prohibido reentrenar o cambiar configuración |

**Orden de train recomendado (familias):** (1) entrenar el preview familiar con
\(\pi_c\) congelado; (2) persistir checkpoint (`final.pt` / `archive.pt`);
(3) entrenar combate **bajo** ese preview (live `PokeEnvBattleBackend` +
`choose_on_teampreview=True`); mock combat sigue sin fase preview. Fallback
`/team 1234` solo si falta el artefacto. Conclusión usa los mismos players
cableados (`PipelineSpec.preview` + `preview_checkpoint`). Los MCTS no tienen
entrenamiento por gradiente: `n_sims`, Top-K, solver y rollout se congelan igual
que un checkpoint.

### Flujo de evaluación final

1. Finalizar el agente preview correspondiente y registrar su path.
2. Finalizar training de combate (bajo ese preview) y escoger `final.pt` /
   `best_elite.pt`.
3. Registrar combat, preview y paths en `pipelines.json`.
4. Congelar snapshot de equipos, seed, lista y orden de pipelines.
5. Ejecutar los mismos pares A/B con swap para todos los cruces.
6. Reportar WR, Wilson 95 %, puntos, fallos y DQ sin actualizar agentes.

El protocolo normativo de volumen, swaps, ranking, retries y CLI es
[`conclusion_eval_protocol.md`](conclusion_eval_protocol.md).

### Tera off de extremo a extremo

Regulation M-C mantiene Mega y desactiva Terastallization en **ambas** etapas.
Preview no debe derivar features que presupongan una Tera elegible; combate
conserva el id 22 solo por paridad de layout, con máscara cero. Training,
inferencia, simuladores MCTS, players de poke-env y el harness de Conclusión
deben coincidir en `TERASTALLIZATION_ENABLED=False`. Un checkpoint que aprendió
con Tera on no es compatible con este benchmark aunque sus dimensiones encajen.

---

## 8. Non-goals (explicit)

- Expectimax live \(V(s)\) as Ng potential \(\Phi(s)\) inside \(R_t\) — **forbidden** (stochastic / anytime / \(\pi_{\mathrm{opp}}\)-dependent).
- DDQN \(Q(s,\cdot)\) as Ng potential \(\Phi(s)\) inside \(R_t\) — **forbidden**.
- Node `@smogon/calc` inside env `step()` — **forbidden for observation v1** (`obs_abilities=False`). Allowed since v1.33 for observation v2.1 only as one batched request per observation (user decision 19-11-2026: exact damage features; measured throughput ≥ 480 steps/s worst case vs ~300 needed).
- Magical per-move bonuses (Tailwind, Fake Out, Sub break, etc.) inside \(R_t\) — **forbidden**.
- Treating harness truncate as Loss — **forbidden**.
- DDQN v1.2: PER / n-step / Rainbow / preview-in-MDP / self-play / train-on-L2 — **forbidden** (see §6.b).
- Masked PPO v1.0: joint-576 primary policy, PFSP, value-clip, train-on-crash — **forbidden** (see §6.a).
- Open-loop opp sampling as the primary model inside §6.d — **forbidden** (use cell PUCT + Nash).
- QD-PPO v1.0: ME-ES weight noise / shared critic / expand-\(\Omega\) as primary diversity / BD inside \(R_t\) / random-only archive seed — **forbidden** (see §6.e).
- QD-PGA v1.0: mutation→replay / per-elite critic / expand-\(\Omega\) as primary diversity / BD inside \(R_t\) — **forbidden** (see §6.f).
- QD-PPGA v1.0: genetic mutation / continuous DQD measure grads / per-elite critic / expand-\(\Omega\) as primary diversity / BD inside \(R_t\) — **forbidden** (see §6.g).

---

## Changelog

| Version | Date | Notes |
|---------|------|-------|
| **v1.50** | 2026-12-11 | Optional, default unchanged (protocol §4.53, §3.h). `combat_vocab='md2'`: the battle observation ends with 40 indices of names that the M-C vocabulary lacks, read by zero-initialised tables in the Pokémon encoder (PPO and DDQN). Warm starts keep the field-turn weights when the source checkpoint already used them. |
| **v1.51** | 2026-12-12 | Optional, default unchanged (protocol §4.54). Own-team pool: `--agent-team` / `PS_PREVIEW_OWN_TEAM` accept a folder with one export per team (`load_agent_team`); the env draws one per series (`pick_own_team`, own generator, seed + 15485863) and the preview one per episode. `PS_TEAM_EXCLUDE_DIR` removes those sheets from every foe split. Episode and diagnostic records add `equipo_propio` / `clase_propia`. |
| **v1.52** | 2026-12-16 | Optional, default unchanged (protocol §4.56). `obs_mega_live` (`--obs-mega-live 1`, `RL_OBS_MEGA_LIVE=1`; PPO and DDQN config, saved in the checkpoint). Fix for the finding of the online game of 16-12: with its Mega Stone, a Pokémon's battle profile used the Mega form (ability, types, stats, calculator species) before it mega-evolved, so Raichu with Raichunite Y showed No Guard instead of Lightning Rod. With the flag, the profile follows the **current** form (`PreviewMonFeat.mega_now` = `MonSnapshot.mega_evolved`). A new block `MEGA_DIM` = 882 (`showdown/rl/mega_obs.py`) describes the possible Mega in parallel: per Pokémon (10 × 65: potential, mid stats, types, ability flags and type), 6 matrices 4 × 6 with the Mega of one side (damage both ways, speed) and 11 features per own move (damage, KO and effectiveness against the foe's Mega, redirection if the foe mega-evolves, our Mega version). "Potential" = holds its own stone, not yet mega-evolved, not fainted, its side has not used the Mega. The block goes after the plan block and before the names; the structured encoder passes it raw, so a warm start from a checkpoint without it adds zero columns to the first torso layer. Symmetry permutations cover the block. Extra calculator requests: mid mode only, ~+47 % per observation when some Pokémon has potential. Team Preview unchanged. Evaluation-only ablation `RL_SERIES_MEMORY_BLANK=1`: the series-memory block is always the "game 1, no history" vector (same size), for R-MG3. |
| **v1.54** | 2026-12-26 | Optional, defaults unchanged (protocol §4.71, pre-registered, not run). `qd_ppo.train2 --control --dense-until F`: the learner blends Candidate 2 with Candidate 1, `share·C2 + (1−share)·C1`, with `share` going linearly from 1 to 0 at fraction F of training; workers still compute Candidate 2. `--gamma g` overrides the checkpoint discount and is saved with it. Fitness and evaluation stay Candidate 1. Foe pool v6 (§4.70): `pool_v3 --near-cap 3 --prev DIR` (at most 3 near-clones per team, clone groups keep their previous split). |
| **v1.53** | 2026-12-26 | Optional, default unchanged (protocol §4.69, pre-registered, not run). `obs_tactic` (`qd_ppo.train2 --obs-tactic 1`, `RL_OBS_TACTIC=1`; PPO config, saved in the checkpoint; DDQN does not support it). New block `TACTIC_DIM` = 132 (`showdown/rl/tactic_obs.py`), after the Mega block and before the names: value of switching (36), speed if either Tailwind or Trick Room changed state (56), combined damage of the two actives in both directions (16) and foe habits in the current game (24). The first three parts are computed from the `pairs` matrices and the same speed function; the habits come from the battle log (`BattleHistory.habits`, `MonHistory.game_moves / game_protects / game_switch_outs`, `BattleSnapshot.foe_habits`). A switch is voluntary when it happens before the first move of the turn and the Pokémon that leaves has not fainted. No extra calculator requests; about 1.2 ms per observation on the laptop. A warm start adds zero columns to the first torso layer, so play is identical at the start. Symmetry permutations cover the block. The human anchor (`set_anchor`) accepts an imitator without the block and drops those columns for it. Evaluation-only ablation `RL_TACTIC_BLANK=cambio,velocidad,dano,habitos` sets those parts to zero. |
| **v1.49** | 2026-12-11 | Optional, default unchanged (protocol §4.52). `PREVIEW_VOCAB=md2`: identity vocabulary of Team Preview with every name legal in Reg M-D according to the Showdown validator (`scripts/export_legal_names.js`, PS `7aa073fb2`): 304 species, 178 items, 228 abilities; OBS_DIM 10 980 (`md`: 156 / 104 / 122 and 7 044). It extends `md` without moving indices. Checkpoints of any earlier vocabulary (`mc`, `md`) load under a later one, with an adapter to play or with widened weights to keep training. Cosmetic forms (Vivillon, Alcremie) share the index of the base form. The battle observation still uses the M-C vocabulary. |
| **v1.48** | 2026-12-10 | Optional, default unchanged (protocol §4.51). `PS_TEAM_POOL=v3`: pool v2 intact plus new Reg M-D teams, read from `PS_POOL_V3_DIR` (outside the repository), with a new held-out split `PS_TEAM_SPLIT=eval_md`. The `eval` split stays the same 100 teams. The Reg M-D guard accepts v2 or v3. |
| **v1.47** | 2026-12-10 | Series mode BO3 (§3.f) with fixed matchups (QD family, protocol §4.50). `start_match` always starts a new series (`PokeEnvBattleBackend.break_series`): before, the foe change was deferred and the previous teams were reused, so paired matchups were not paired. New match keys: `foe_team` (team key of the active pool) and `bo3` (play the whole series; the worker returns `match_continues` until it is decided). Returning to sampled episodes restores the env's own team split. Seeds: when the foe changes between series, the teams now come from the reset seed; before, they came from an unseeded draw (same distribution). `SubprocVecVGCEnv` / `SyncVecVGCEnv` report the real foe after `set_opponents`. |
| **v1.46** | 2026-12-07 | Optional, default unchanged (Reg M-D line v3, protocol §4.48, "option 2"). `PREVIEW_OBS_FIELD=1` / preview `--obs-field 1` (`obs_field` in `PreviewPPOConfig`; old checkpoints load with False): the preview pair matrices `D_us→foe`, `D_foe→us` and `S` average over field scenarios for each pair. Weather and terrain come from the effective ability (Mega included) of the 12 mons: weight 1 if set by one of the pair, 0.5 split among setters if set only by others (rest = empty field). Fairy / Dark Aura of another mon counts with probability 1 / 0.5. Effects: sun / rain on Fire / Water (Utility Umbrella, Cloud Nine, Air Lock); sand SpD and snow Def boosts; Weather Ball; Solar Power, Protosynthesis, Sand Force, Quark Drive, Hadron Engine; electric / grassy / psychic terrain ×1.3 for grounded attackers, misty halves Dragon, grassy halves Earthquake / Bulldoze, psychic blocks priority on grounded targets; Swift Swim / Chlorophyll / Sand Rush / Slush Rush / Surge Surfer double speed. Same observation size; off = bit-identical to v1.45. The frozen preview applies the checkpoint's `obs_field` through `preview_obs_scope`, not the environment's. |
| **v1.45** | 2026-12-06 | Optional, defaults unchanged (Reg M-D line, protocol §4.46). `PS_TEAM_POOL=v1|v2`: `v2` = 300 teams (213 M-C v1 capped at 3 per clone group + 47 M-D + 40 M-C Las Vegas 2027), split `team_split_v2.json` (train 200 / eval 100 / val 30 / fit 170). `PS_TEAM_MD_PROB` ∈ [0, 1] (default 0): probability that a training foe (`train` / `fit` only) gets an M-D team. `PREVIEW_VOCAB=mc|md`: `md` extends the M-C identity vocabulary append-only (species 156, items 104, abilities 122). Frozen M-C preview checkpoints load through an input adapter (new entries → unknown index), with identical decisions. `--init-from` and `preview_bc --init` widen the M-C weights to the M-D input instead (new entries start as the unknown column and can learn). The battle observation always uses the M-C mon layout (`encode_mon_mc`), so PPO / DDQN / BC battle checkpoints are unchanged under `PREVIEW_VOCAB=md`. Regulation layer `showdown/regulation.py` (`CHAMPIONS_DEX=md`): patches `moves.json` and poke-env move data with the M-C→M-D delta (accuracy / secondary chance), adds Order Up and Doodle, and sets the new Mega abilities (Water Compaction, Special Order) for the heuristics. M-D battles need the M-D engine folder (PS `7aa073fb2`, damage-calc `70dfff3`), `POKEMON_MODE=gen9championsvgc2026regmdbo3`, `INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd` and a separate calc port and cache. |
| **v1.44** | 2026-12-06 | Optional, default unchanged (Reg M-D preparation): `CHAMPIONS_DEX=mc|md` selects the preview dex snapshot. `mc` (default) = `API/JSONs/champions_dex_snapshot.json`, PS `5b01be810`, unchanged. `md` = `champions_dex_snapshot_md.json`, PS `7aa073fb2`: Heatran-Mega gets Water Compaction, the three Tatsugiri-Mega forms get Special Order (new ability `specialorder`), and Heatranite, Tatsugirinite, Latiasite and Latiosite become legal. It also brings the December 2026 balance patch: Rock Slide 95 % with 20 % flinch; Frost Breath, Metal Sound, Screech and Steel Wing at 100 %; Choice Band/Specs, Assault Vest, Weakness Policy, the orbs and Mirror Herb become legal. Preview ability flags, with no dimension change: `specialorder` → `power`, `watercompaction` → `bulk`. No mon in the M-C pool or vocabulary has either ability, so M-C observations are identical. The M-D species are outside the frozen identity vocabulary, so they map to the unknown index. Battles, the calc and the server stay on M-C (`5b01be810` / damage-calc `bacbbfc`). Correction (same day): the updated PS (`7aa073fb2`) still has the Reg M-C formats (hidden from search, with the M-D legality minus Heatran, Latias, Latios, Tatsugiri, their stones, Choice Band/Specs, Assault Vest, Weakness Policy, the orbs and Mirror Herb). M-C and M-D share `mod: 'champions'`, so M-C on the new PS plays with the December balance patch, and M-C runs stay pinned for reproducibility. |
| **v1.43** | 2026-12-06 | Optional diagnostics, defaults unchanged (protocol §4.45): `PREVIEW_EXCLUDE=species[,…]` masks preview actions that bring those own species (the frozen preview picks its best formation among the rest); `policy_diag --foe-weather sun|rain|sand|snow` keeps only class teams whose effective ability (Mega included) sets that weather. |
| **v1.42** | 2026-12-06 | Optional, defaults unchanged (protocol §5.42 annex): `PREVIEW_TR_CURRICULUM=p` makes the preview environment draw the foe team from the training split's trick_room-class teams with probability p (own RNG; no change to the usual draw when off). |
| **v1.41** | 2026-12-05 | Optional, defaults unchanged (protocol §4.42, option D): `RL_TR_CURRICULUM=p` draws the foe team from the training split's trick_room-class teams with probability p for the foes in `RL_TR_CURRICULUM_FOES` (default `human_bc,greedy_joint_arq3,greedy_joint_arq4`); training splits only, own RNG (no change to the usual draw when off); logged in `train_metrics.jsonl` `run_meta.foe_pool`. |
| **v1.40** | 2026-12-05 | Optional, defaults unchanged (protocol §4.39, BC7): `PREVIEW_FOE_PILOT` accepts a comma list (one foe per preview worker, round-robin) and `greedy_joint_arq3` as a preview foe. `policy_diag --save-replays` writes each game's Showdown log (jsonl, §4.38). |
| **v1.39** | 2026-12-05 | Optional, defaults unchanged (protocol §4.37, BC6): field turns left in the snapshot and the obs (`obs_field_turns`) and foe plan block (`obs_foe_plan`, `PLAN_DIM` = 11) — §3.g. Symmetry extends to the plan block; warm start keeps the function (new columns at 0, turn columns zeroed). Preview trainer: `--init-from`, foe pilot `greedy_joint_arq4` (`PREVIEW_FOE_PILOT`), foe teams by `arq4_weights` (`PREVIEW_FOE_ARQ4_WEIGHTS=1`). |
| **v1.38** | 2026-12-01 | Optional, defaults unchanged (protocol §4.25): `--reward-hp-self k` on the PPO / DDQN trainers sets `RL_REWARD_HP_SELF` (existing symmetric term: Candidate 2 subtracts k·W_HP per 100 % of own HP lost) before the vector env spawns, and records it in `train_meta.serie_bo3.reward_hp_self`. Foe `greedy_joint_arq4` follows `L4_VERSION` / `L4_V3_READS` (level 4 v3, greedy_joint spec 1.10). |
| **v1.37** | 2026-11-30 | Optional, defaults unchanged (protocol §4.24): `RL_AUX_TARGETS=1` makes vector-env workers return `aux_species` (species key of each of the 6 foe obs blocks, `observation._foe_slots` order) with every obs and `aux_labels` ({species: (brought, lead)} from `GameRecord`) when a game ends; used by the auxiliary opponent-modeling head (`aux_targets.py`). Obs / Reward / Action unchanged. |
| **v1.36** | 2026-11-30 | Optional, defaults unchanged (protocol §4.23): live foe `greedy_joint_arq4` (greedy_joint level 4) with foe-team oversampling of plan teams (`RL_ARQ4_WEIGHTS`); `RL_PREVIEW_SEARCH=1` uses G's search preview for PPO / DDQN (diagnostic); `policy_diag --context` now counts per-side habits (actions, Protect, voluntary switches, setup, attacks into Protect). Obs / Reward / Action unchanged. |
| **v1.35** | 2026-11-27 | **BO3 series support for PPO v3 / DDQN v2 (protocol §4.16; user decision after the web series against people; all off by default, v1/v2 unchanged).** (1) Consecutive-Protect mask (§2, `RL_MASK_PROTECT_STREAK`). (2) Series-memory block (§3.e, `RL_OBS_SERIES_MEMORY`, `MEM_DIM` = 69, `OBS_DIM_MEMORY` = 6401) with symmetry extension and zero-init warm start. (3) Series mode BO3 in the live backend (§3.f, `RL_SERIES_BO3`) with series metrics in the training logs and `policy_diag --series`. (4) Optional series-conditioned frozen preview (`PREVIEW_SERIES_CONDITION`). |
| **v1.34** | 2026-11-25 | **BD₂ = focus fire rate** (user decision for I 2.0): the live I 2.0 smoke showed PPO almost never hard-switches (BD₂ ∈ [0, 0.025]), so the QD archive was effectively one-dimensional. `RL_BD2=switch` restores the hard switch rate. `BehavioralTracker.metrics()` reports both. Vector env: `start_matches` and `{opponent, seed, split}` next-match dicts (paired QD evaluation). |
| **v1.33** | 2026-11-19 | **Observation v2.1: real damage calculator + full ability/move/item corrections (P5 complete; user decisions, memorizacion_equipos §18.1).** (1) Damage features (our moves vs each foe in 3 modes, vs ally for spread, foe moves vs ours, pair matrix 4×6 both ways) come from `@smogon/calc` Champions (damage-calc `bacbbfc`), built by `showdown/rl/obs_calc.py` with field effects as in reality: Fairy/Dark Aura and Aura Break from any of the 4 actives, the four Ruin abilities, screens, Friend Guard, Battery, Power Spot, Steely Spirit, Last Respects (fainted allies), effective Mega forme. Semantics kept: mid = mean of the roll range × accuracy, max/min = best/worst stats and roll. One batch per observation (~230 requests), fallback to the Python estimate with a circuit breaker; per-episode usage (`obs_calc`) is logged with `foe_state`. (2) Non-damage effects in Python: priority (Grassy Glide in Grassy Terrain, Gale Wings, Prankster), speed (Iron Ball, Surge Surfer), immunities (Bulletproof, Soundproof, Overcoat, Magnet Rise), Sturdy blocks one-hit KO at full HP, Telepathy. Quick Claw / Quick Draw (random) not modelled. (3) Move profile (shared with the preview, `preview_move_mods`): Liquid Voice → Water, Weather Ball with own weather setter, power abilities; cache keyed by version. Audit of legal effects: `API/JSONs/damage_effects_audit.json` (128 abilities, 173 moves, 57 items). Versioned per checkpoint (`obs_abilities`, combat and preview); v1 checkpoints load as False and keep the old observation. Same OBS_DIM. |
| **v1.32** | 2026-11-18 | **Ability corrections in the observation's damage estimate (P5)** — Liquid Voice (movimientos de sonido → Agua: el Hyper Voice de Primarina contaba como Normal; con sol y contra Venusaur la obs decía ×1 y el real era ×0,375, hallazgo de la prueba online), habilidades de potencia (Tough Claws, Iron Fist, Strong Jaw, Mega Launcher, Sharpness, Punk Rock, Technician, Sheer Force, Fairy/Dark Aura, Parental Bond, Water Bubble) y defensivas (Thick Fat, Heatproof, Water Bubble, Purifying Salt, Fluffy) en `move_damage_frac`, el código de efectividad, el aviso de redirección y el tipo de los movimientos rivales. Same OBS_DIM; the shared move profile (`team_preview_obs._move_infos`, used by the preview) is unchanged. Per checkpoint: `PPOConfig/DDQNConfig.obs_abilities` (default **True** for new training, user decision: PPO and DDQN); checkpoints without the key (PPO v1, earlier DDQN) load as False and keep the old observation. Trainers export `RL_OBS_ABILITIES` from the agent config (workers inherit it); `build_observation*(…, abilities=)` and the PPO/DDQN players and `policy_diag` use each checkpoint's flag, so v1 and v2 can play in the same process. |
| **v1.31** | 2026-11-18 | **New optional training opponents (PPO v2 candidates)**: `greedy_joint_arq` (greedy_joint with archetype level 2 on that instance only, via `wrap_archetype_level`; validated like greedy_joint, same near-tie draw) and `ppo_v1` (frozen PPO v1 checkpoints from `PPO_FOE_CHECKPOINTS`, one at random per battle, CPU, playing the agent's own team = mirror match). Both are opt-in through `--phases`; with `--expand-omega` they enter Ω with weight 1.0. `policy_diag` accepts them via `--foes` (appended after the 4 default foes, so existing seeds are unchanged) and adds `--sample/--temperature` for PPO. Defaults unchanged. |
| **v1.30** | 2026-11-17 | **Symmetry default per agent** (`symmetry.sym_aug_enabled(flag, default)`): PPO on (user decision after queue 12: +6.2 pts vs `eval` teams, z ≈ 3.9, 2 seeds at 1M), DDQN and the QD-PGA critic off. `RL_SYM_AUG=1/0` forces it on/off for every agent. DDQN regularization (weight decay 0.01 + dropout 0.1) on by default (ddqn_spec 1.20). Evaluation reports the final checkpoint as primary (protocolo §3c.2). |
| **v1.29** | 2026-11-16 | **Held-out validation on by default in the DDQN and PPO trainers** (user decision after queue 8; `showdown/rl/foe_pool.trainer_defaults`, scoped to `main`, so preview trainers, diagnostics and tests keep the old default). Training foes come from `fit` (170 teams) and periodic validation / `best.pt` selection uses `val` (30 never-trained teams); `RL_HOLDOUT_VAL=0` restores training-team validation. Evidence: `val` tracks `eval` (~40 % vs heuristics) while training-team validation showed ~85 % (docs/memorizacion_equipos.md §5). Synthetic foes (`RL_FOE_SYNTH`) stay off: no gain on `eval` in 2 seeds. |
| **v1.28** | 2026-11-16 | **New defaults (user decision after pre-kickoff pilots).** (1) **Ally-damage mask on** (`pe_slot_mask` → `_filter_ally_damage`; all RL methods using slot/joint masks, training and inference): damaging moves aimed at the own ally are masked; status moves on the ally (Helping Hand, Coaching…), Pollen Puff and moves the ally's ability absorbs (Lightning Rod, Storm Drain, Water/Volt Absorb, Motor Drive, Dry Skin, Flash Fire, Well-Baked Body, Sap Sipper, Earth Eater, Justified) stay legal; spread moves are untouched. Evidence: pilot P6 (T0_base config, 400k, seed 0) 44.0 % validation vs 30.0 % without (z ≈ 3); DDQN otherwise spent ~7 % of slot decisions (2.3 % after 1M steps) on damaging ally attacks; symmetric HP reward (P5) did not reduce them. Known limit: also blocks rare legitimate plays (e.g. triggering the ally's Weakness Policy). `RL_MASK_ALLY_DAMAGE=0` restores the previous mask. (2) **Symmetry augmentation off** (§3.d; `RL_SYM_AUG=1` re-enables): no consistent benefit (DDQN 1M 85.0 vs 81.0 %; PPO 400k 92.0 vs 90.7 %; 400k ablation diagnostic: without symmetry +10 pts in 3 seeds). **Checkpoints trained before v1.28 used the old mask and symmetry.** |
| **v1.27** | 2026-11-16 | **Foe state-contrast logging.** Validated heuristic foes already compared their internal mirror (repo `Battle`/`Battler`/`Pokemon`) with poke-env every turn (`battle_state_check`), but in RL training the report was discarded. `PokeEnvBattleBackend` now returns per-episode `foe_state` (checks, mismatches, feed errors, up to 3 samples) in the step meta; it flows through `_lite_info` to DDQN episodes/windows, PPO `update` records and a final `foe_state` record in `train_metrics.jsonl`, and per game in `policy_diag`. The first 5 episodes with mismatches print a console warning. Measured cost of the contrast: 0.1–0.3 % of an env step (greedy_joint 0.15 ms of 104 ms; expectimax 0.11 ms of 177 ms), so it stays on. The RL agents themselves do not use the repo classes (observation from poke-env); their checks are `live_validation`, `obs_audit` and `PS_RL_STRICT`. Obs/Reward/Action unchanged. |
| **v1.26** | 2026-11-16 | **Training foe pool options (all off by default; sampling is bit-identical without them).** Response to measured memorisation: DDQN mini kick-off best.pt won 84.2 % vs `train` foe teams but 50.0 % vs unseen `eval` teams. (1) `RL_HOLDOUT_VAL=1`: training foes from `fit` (170 = `train` minus `val`), periodic validation from `val` (30 teams carved from `train` by clone groups, stratified; stored in `team_split.json`; `train`/`eval` unchanged). (2) `RL_TRAIN_SUBSET=N`: first N training teams in a fixed hash order (nested subsets, for a scaling curve). (3) `RL_FOE_SYNTH=p`: with probability p the foe plays a synthetic team from `showdown/rl/data/synth_teams.json` (2 000 variants of `fit` teams with 1–3 mons replaced by other `fit` mons with their full real sets; species clause by dex number and item clause; Showdown Reg M-C validator; combinations present in `fit`/`val`/`eval` excluded). Only training splits are affected, never `val`/`eval`. `PokeEnvBattleBackend(team_split=...)` sets the split per env and exposes `last_foe_team`. Code: `showdown/rl/foe_pool.py`, `showdown/rl/synth_teams.py`. See `docs/memorizacion_equipos.md`. Obs/Reward/Action unchanged. |
| **v1.25** | 2026-11-15 | **Optional fixed agent team.** `EnvSpec.agent_team` (path to an export file, loaded as `TeamMeta` inside the worker) and `PokeEnvBattleBackend(our_team=...)`: the agent keeps one team across resets while the foe still samples its own from the `train` group at every reset (per-episode seed `seed + 7919 · episode`). Empty = both teams sampled (previous behaviour). DDQN uses `showdown/rl/data/ddqn_team.txt` by default (`--agent-team pool` to sample); other methods unchanged. New `team_factory.team_from_export` / `load_team_file` (validates 6 mons, 4 moves, ≤ 66 SP and ≤ 32 per stat). Obs/Reward/Action unchanged. |
| **v1.24** | 2026-11-15 | **Train/eval team split (200/100).** Live RL training (`PokeEnvBattleBackend`) and Team Preview training sample teams only from the `train` group of `showdown/inference_sim/team_split.json`; the foes' SP prior and expectimax worlds are built from `train` as well (`PS_TEAM_SPLIT`, default `train` in RL processes). The 100 `eval` teams are used only by the Conclusion round-robin. Split by clone groups (teams with the same 6 species stay together: no eval team shares its 6 species with a train team) and stratified by species frequency. Purpose: the final evaluation must measure play on unseen teams, not memorised opponents (each foe team is seen ~800 times in 2M steps, and the net learns their true SP spreads). `PS_TEAM_SPLIT=all` restores the previous behaviour. See `docs/protocolo_evaluacion.md` §2b. Checkpoints trained before this change saw the eval teams. |
| **v1.23** | 2026-11-15 | **Forced-switch masks follow Showdown's rule** (`sim/side.ts`: `forcedPasses = forced slots − possible replacements`). A forced slot may `pass` only when there are more forced slots than replacements; with both actives fainted and one replacement, exactly one slot switches and the other passes (never both pass); with one forced slot and a replacement, it must switch. `slot_action_to_pe_order` now keeps a legal `pass` in a forced slot instead of turning it into a switch to the same mon as the other slot. Before, the mask allowed `(pass, pass)` and the duplicate switch was discarded: **~2.7 % of live steps fell back to a random order** (11/403 in the live validation), storing in the replay an action that was not executed. Found by `showdown.rl.live_validation` (checklist B); after the fix: 0/902. |
| **v1.22** | 2026-11-15 | **Pre-kickoff fixes (DDQN plan items 1, 6, 3).** (1) `MockBattleBackend.step` returns a new snapshot each step, like the live backend: the observation memo keys on snapshot identity, so the mock froze the obs at the first turn of each episode (smoke tests and `--mock` runs only; live training unaffected). (6) **Stable foe block order:** the rest of the foe sheet is sorted by species only and excluded mons stay as zero blocks in place; before, revealing a mon (seen-first sort) or excluding one shifted the other blocks mid-battle. **Obs semantics change → checkpoints trained before v1.22 are not comparable.** (3) `DDQNPlayer.choose_move` no longer swallows exceptions silently: `DecisionStats` counts decisions, exceptions by type and adapter order fallbacks, logs the first `PS_RL_GUARD_LOG_N` (5) tracebacks, and re-raises with `PS_RL_STRICT=1` (the training path already propagated errors and counted fallbacks in `train_metrics`). Tests: `tests/test_rl_prekickoff.py`. |
| **v1.21** | 2026-11-15 | **Training foes with near-tie sampling** (`PokeEnvBattleBackend`, default on): greedy_joint samples uniformly among pairs within 8 points of its best (`tie_margin=8`, ~14 % of decisions differ from the deterministic choice, −0.2 pts n.s.) and expectimax_bayesian samples in its phase 1 (`phase1_tie_margin=3`, ~4 %, −0.06 pts); greedy_solo and random unchanged. Set per foe instance (`apply_foe_tie`), not via process-wide env vars. Purpose: the RL agent should learn to play, not exploit a foe that always answers the same state the same way. `PS_RL_FOE_TIE=0` (or `tie=False`) restores deterministic foes. **Evaluation is unchanged:** `run_robust_e2e` and the Conclusion round-robin use the deterministic frozen versions (greedy v1.8, expectimax v1.9). In-training evaluation built on `PokeEnvBattleBackend` (e.g. checkpoint validation) also sees sampling foes unless disabled. Measurements: `docs/diversidad_baselines.md`. Obs/Reward/Action unchanged. |
| **v1.20** | 2026-11-15 | **Structured encoder** (§3.c) in all RL networks: one shared sub-MLP per block type (mon / own move / foe move; preview mon), embeddings concatenated in order → 1272 (combat) / 876 (preview) instead of the raw 6332 / 5676; 2.4–3.8× fewer parameters. **Symmetry augmentation** (§3.d): Z2³ (our a/b, foe a/b, reserves) on DDQN replay and critics (exact) and as a consistency loss for PPO-family actors. **Fix** ally target of slot 0: it was sent as Showdown −1 (itself), so slot 0 could never target its ally; now −2 (slot 1 keeps −1). `RL_OBS_ENCODER=flat` / `RL_SYM_AUG=0` for ablations. Checkpoints before this change are incompatible. |
| **v1.19** | 2026-11-14 | **Heuristic foes validated** in live training (`PokeEnvBattleBackend`): greedy_solo / greedy_joint / expectimax_bayesian run with the validated wrapper (IAP mirror, opponent OTS, their default SP mode, leave-one-out meta prior), the same information as in `run_robust_e2e`, so "beating joint" means the same in every thesis experiment. Before, foes were raw poke-env players (opponent stats = raw species bases, HP in %), ~2 pts weaker (validated vs raw joint 52.3%, 5100 BO3). `PS_RL_FOE_VALIDATED=0` restores raw foes; teams given as export strings (no TeamMeta) also fall back to raw. Obs/Reward/Action unchanged; RL results vs heuristics before this change are not comparable. |
| **v1.18** | 2026-11-14 | **ObsSpec v2** (6332D, §3): full OTS per mon (same encoder as preview), state, history from the protocol, P(brought)/excluded foe mons, move slots aligned with actions (damage, KO possible/guaranteed, priority blocked, redirection, lock), foe move slots, pair matrices, field + last-turn summary. **ActionSpec v2**: 40 ids per slot, mega as a flag on each move×target (16–31), joint 1600. Training mask = inference mask (`valid_orders`). Foe material counts seen mons (unseen = healthy): fixes spurious HP/KO jumps. Own team filtered to the 4 brought. Replays float16 + lazy growth. |
| **v1.17** | 2026-11-14 | **Team Preview obs v2** (§6.i–k): full Open Team Sheet encoding from the frozen Champions dex snapshot (5676D) replaces 512D species-only obs. Preview checkpoint score = paired `MEAN_WR` on fixed contexts. DDQN: explicit `epsilon=0` is always greedy; `DDQN_REQUIRED`. Training metrics JSONL (`train_metrics.jsonl`) for combat and preview. Combat Obs/Reward/Action unchanged. |
| **v1.16** | 2026-10-11 | Combat train/infer under **frozen family preview** (`frozen_preview.py`); preview trains persist weights; fallback `/team 1234`. Order: preview → combat. |
| **v1.15** | 2026-10-11 | Documenta pipelines de Conclusión, pairing familiar de Team Preview, separación training/inferencia y Tera off end-to-end. Índice de lectura: [`SPECS_INDEX.md`](SPECS_INDEX.md). Specs combate enriquecidas (DDQN/PPO v1.4, MCTS/QD v1.3); preview v1.2; heurísticas v1.4. Sin cambio estructural de Obs/Reward/Action/BD. |
| **v1.14** | 2026-10-11 | **Reg M-C format rule:** Terastallization **off** (`showdown/format_rules.py`); ActionSpec id 22 reserved/masked; Mega remains. Heuristic + RL paths force `can_tera=False` / no `terastallize`. |
| **v1.13** | 2026-10-11 | **TeamPreviewQDPGASpec** (§6.k): [`team_preview_qd_pga_spec.md`](team_preview_qd_pga_spec.md) v1.0 + `showdown/rl/team_preview_qd_pga/`. Reuses Flat-360 / 512D; combat Obs/Reward/Action unchanged. |
| **v1.12** | 2026-10-11 | **TeamPreviewNashSpec** (§6.j): [`team_preview_nash_spec.md`](team_preview_nash_spec.md) v1.0 + `showdown/rl/team_preview_nash/`. Reuses Flat-360 / 512D; combat Obs/Reward/Action unchanged. |
| **v1.11** | 2026-10-11 | **TeamPreviewMaskedPPOSpec** (§6.i): [`team_preview_masked_ppo_spec.md`](team_preview_masked_ppo_spec.md) v1.0 + `showdown/rl/team_preview_*`. Combat Obs/Reward/Action unchanged. |
| **v1.10** | 2026-10-10 | **Editorial:** exclusive RL specs bumped to **v1.1** (Spanish, tribunal-readable: “por qué existe”, glosario, fortalezas/límites) — [`ppo`](ppo_spec.md), [`ddqn`](ddqn_spec.md), [`mcts_puct`](mcts_puct_spec.md), [`mcts_puct_nash`](mcts_puct_nash_spec.md), [`qd_ppo`](qd_ppo_spec.md), [`qd_pga`](qd_pga_map_elites_spec.md), [`qd_ppga`](qd_ppga_spec.md). **No** Obs/Reward/Action/BD semantic change. Expectimax preview contract refined in [`expectimax_bayesian_spec`](expectimax_bayesian_spec.md) **v1.1** (§3; heuristic baseline, not Obs/Reward). |
| **v1.9** | 2026-10-10 | **HeuristicBaselinesSpec** (§6.h): exclusive specs [`random`](random_spec.md) / [`greedy_solo`](greedy_solo_spec.md) / [`greedy_joint`](greedy_joint_spec.md) / [`expectimax_bayesian`](expectimax_bayesian_spec.md) v1.0 + umbrella [`heuristic_agents_spec`](heuristic_agents_spec.md) v1.1. Obs/Reward/Action structural semantics unchanged. |
| **v1.8** | 2026-10-10 | **QD-PPGASpec** (§6.g): [`docs/qd_ppga_spec.md`](qd_ppga_spec.md) v1.0 + `showdown/rl/qd_ppga/`. Proximal-only + arborescence. |
| **v1.7** | 2026-10-10 | **QD-PGA-MAP-ElitesSpec** (§6.f): [`docs/qd_pga_map_elites_spec.md`](qd_pga_map_elites_spec.md) v1.0 + `showdown/rl/qd_pga/`. Shared \(V_\phi\), hybrid mut/PG. |
| **v1.6** | 2026-10-10 | **QD-PPOSpec** (§6.e): [`docs/qd_ppo_spec.md`](qd_ppo_spec.md) v1.0 + `showdown/rl/qd_ppo/`. Grid MAP-Elites + Masked PPO. |
| **v1.5** | 2026-10-10 | **MCTS–PUCT/NashSpec** (§6.d): [`docs/mcts_puct_nash_spec.md`](mcts_puct_nash_spec.md) v1.0 + `showdown/rl/mcts_puct_nash/`. SM-MCTS B1. |
| **v1.4** | 2026-10-10 | **MCTS+PUCTSpec** (§6.c): [`docs/mcts_puct_spec.md`](mcts_puct_spec.md) v1.0 + `showdown/rl/mcts_puct/`. Cand. 1, S2, open-loop. Obs/Reward/Action structural semantics unchanged. |
| **v1.3** | 2026-10-10 | **MaskedPPOSpec** (§6.a): [`docs/ppo_spec.md`](ppo_spec.md) v1.0 + code in `showdown/rl/ppo/`. `info['trunc_reason']` turn_cap vs crash. Obs/Reward/Action structural semantics unchanged. |
| **v1.2** | 2026-10-10 | **DDQNSpec** (joint Double DQN): 576 actions, `valid_orders` joint mask, soft \(\tau=0.005\), \(\gamma=0.95\), frozen hyperparams, `/team 1234` preview outside MDP, `ValidatedDDQNPlayer`, hybrid curriculum, eval suite 200 BO1. DDQN = main value path; BDQN/IQL = ablations. Obs/Reward/Action structural semantics unchanged. |
| **v1.1** | 2026-09-15 | Frozen unified sheet: Action/Obs/Reward/BD/Matrix + curriculum, L2 `skip_buffer`, local damage heuristic, hard-switch BD₂, BC from internal bots, Gymnasium terminated/truncated |
| v1.0 | — | Drafts (Gemini + Cursor triangulation); superseded by v1.1 |

---

*End of frozen contract v1.15. Índice de lectura: [`SPECS_INDEX.md`](SPECS_INDEX.md).*

## Implementation map

| Spec section | Module |
|--------------|--------|
| ActionSpec / masking | `showdown/rl/action_space.py` |
| ObsSpec 1024D | `showdown/rl/observation.py` |
| RewardSpec C1/C2 | `showdown/rl/reward.py` |
| BDSpec | `showdown/rl/behavioral.py` |
| Damage heuristic (no Node) | `showdown/rl/damage_heuristic.py` |
| Gymnasium env | `showdown/rl/env.py` (`VGCEnv`, `MockBattleBackend`) — must expose `trunc_reason` for PPO |
| Live poke-env backend | `showdown/rl/pokeenv_backend.py` (`PokeEnvBattleBackend`) + `pe_adapter.py` |
| **Team Preview QD-PGA (v1.13)** | [`team_preview_qd_pga_spec.md`](team_preview_qd_pga_spec.md) → `showdown/rl/team_preview_qd_pga/` + shared `team_preview_{env,obs,action}.py` |
| **Team Preview Nash (v1.12)** | [`team_preview_nash_spec.md`](team_preview_nash_spec.md) → `showdown/rl/team_preview_nash/` + shared `team_preview_{env,obs,action}.py` |
| **Team Preview Masked PPO (v1.11)** | [`team_preview_masked_ppo_spec.md`](team_preview_masked_ppo_spec.md) → `showdown/rl/team_preview_ppo/` + `team_preview_{env,obs,action}.py` |
| **Heuristic baselines (v1.9)** | Exclusive: [`random_spec`](random_spec.md), [`greedy_solo_spec`](greedy_solo_spec.md), [`greedy_joint_spec`](greedy_joint_spec.md), [`expectimax_bayesian_spec`](expectimax_bayesian_spec.md) → `showdown/battle_bots/{…}/`; umbrella [`heuristic_agents_spec`](heuristic_agents_spec.md) |
| **QD-PPGA (v1.8)** | [`docs/qd_ppga_spec.md`](qd_ppga_spec.md) **v1.2** → `showdown/rl/qd_ppga/` |
| **QD-PGA-MAP-Elites (v1.7)** | [`docs/qd_pga_map_elites_spec.md`](qd_pga_map_elites_spec.md) **v1.2** → `showdown/rl/qd_pga/` |
| **QD-PPO (v1.6)** | [`docs/qd_ppo_spec.md`](qd_ppo_spec.md) **v1.2** → `showdown/rl/qd_ppo/` |
| **MCTS–PUCT/Nash (v1.5)** | [`docs/mcts_puct_nash_spec.md`](mcts_puct_nash_spec.md) **v1.2** → `showdown/rl/mcts_puct_nash/` |
| **MCTS+PUCTSpec (v1.4)** | [`docs/mcts_puct_spec.md`](mcts_puct_spec.md) **v1.2** → `showdown/rl/mcts_puct/` + `battle_bots/mcts_puct` |
| **MaskedPPOSpec (v1.3)** | [`docs/ppo_spec.md`](ppo_spec.md) **v1.3** → `showdown/rl/ppo/` + `battle_bots/ppo` |
| **DDQNSpec (v1.2)** | [`docs/ddqn_spec.md`](ddqn_spec.md) **v1.3** → `showdown/rl/ddqn/` + `battle_bots/ddqn` |
| RL deps | `requirements-rl.txt` (`torch>=2.0.0`; MCTS agents need only numpy) |
| Tests | `tests/test_rl_*.py` incl. `test_rl_qd_ppo.py`, `test_rl_qd_pga.py`, `test_rl_qd_ppga.py` |

`MockBattleBackend` covers offline CI. Live: `VGCEnv(backend=PokeEnvBattleBackend())` with local PS (`node pokemon-showdown start --no-security`).

"""Frozen constants from docs/rl_env_spec.md v1.8."""
from __future__ import annotations

SPEC_VERSION = 'v1.8'

# ObsSpec v2 (rl_env_spec v1.18): OTS completo + estado. Ver showdown/rl/observation.py.
# Antes (v1): 1024 = 128 especie + 256 belief + 128 campo + 128 boosts + 384 movimientos,
# con tipos/especie/item como hash md5 y el segmento belief en cero para DDQN/PPO.
from showdown.rl.team_preview_obs import MON_DIM_MC as OTS_MON_DIM  # noqa: E402  (formato M-C fijo, ver encode_mon_mc)

OBS_VERSION = 2
N_OUR_MONS = 4  # activos a, b + 2 de banca (orden = índice de cambio)
N_FOE_MONS = 6  # activos a, b + 4 restantes de su hoja (orden fijo por especie, v1.22)
MON_DYN_DIM = 58  # estado (40) + incertidumbre SP (6) + historial y traído (12)
MOVE_SLOT_DIM = 81  # por movimiento disponible de nuestros activos (alineado con la acción)
FOE_MOVE_DIM = 43  # por movimiento de la hoja de los activos rivales
FIELD_DIM = 48
PAIR_DIM = 3 * N_OUR_MONS * N_FOE_MONS  # daño us→foe, foe→us, velocidad efectiva
MON_BLOCK_DIM = OTS_MON_DIM + MON_DYN_DIM
OBS_DIM = (
    (N_OUR_MONS + N_FOE_MONS) * MON_BLOCK_DIM
    + 2 * 4 * MOVE_SLOT_DIM
    + 2 * 4 * FOE_MOVE_DIM
    + PAIR_DIM
    + FIELD_DIM
)

# Memoria de serie BO3 (rl_env_spec v1.35; PPO v3 / DDQN v2): bloque opcional al final de la obs con lo
# que el rival hizo en las partidas anteriores de la serie (showdown/rl/series_memory.py). Global + uno
# por bloque rival (alineado con los 6 bloques foe_*). Solo existe si la obs se construye con memoria.
MEM_GLOBAL_DIM = 21
MEM_SLOT_DIM = 8
MEM_DIM = MEM_GLOBAL_DIM + N_FOE_MONS * MEM_SLOT_DIM
OBS_DIM_MEMORY = OBS_DIM + MEM_DIM


# Bloque de plan del BC (protocolo §4.32, paso 3; ``showdown/human_bc/plan_obs.py``): solo lo usan los checkpoints
# del BC con ``plan_obs``; PPO y DDQN no cambian.
PLAN_DIM = 11

# Nombres nuevos del combate (``combat_vocab='md2'``, §4.53; ``showdown/rl/combat_names.py``): por Pokémon, índices de
# especie, objeto, habilidad y habilidad de la Mega que el vocabulario M-C no tiene. Siempre es el último bloque.
NAMES_PER_MON = 4
NAMES_DIM = (N_OUR_MONS + N_FOE_MONS) * NAMES_PER_MON


# Potencial Mega (protocolo §4.56, ``showdown/rl/mega_obs.py``; ``obs_mega_live``): con la bandera, el perfil de cada
# Pokémon es el de su forma ACTUAL y este bloque describe en paralelo la forma Mega que todavía puede aparecer (habilidad,
# tipos, stats) con el daño y la velocidad contra ambas formas. Va después del plan y antes de los nombres.
MEGA_PER_MON = 1 + 6 + 18 + 22 + 18  # potencial, stats, tipos, banderas de habilidad, tipo de la habilidad
MEGA_PAIR_N = 6  # matrices nuestros(4) × rival(6) con la forma Mega de uno de los dos
MEGA_MOVE_DIM = 11  # por movimiento propio (8)
MEGA_DIM = (N_OUR_MONS + N_FOE_MONS) * MEGA_PER_MON + MEGA_PAIR_N * N_OUR_MONS * N_FOE_MONS + 8 * MEGA_MOVE_DIM


# Bloque táctico (protocolo §4.69, ``showdown/rl/tactic_obs.py``; ``obs_tactic``): valor de cambiar, velocidad si cambia
# Tailwind o Trick Room, daño sumado de los dos activos y hábitos del rival en la partida. Va después del potencial Mega y
# antes de los nombres.
TACTIC_DIM = 36 + 56 + 16 + 24


def _bases(mega=None, tactic=None):
    """Tamaños sin el bloque de nombres (memoria × plan × potencial Mega × táctico)."""
    out = []
    for m in (False, True):
        for p in (False, True):
            for g in ((False, True) if mega is None else (bool(mega),)):
                for t in ((False, True) if tactic is None else (bool(tactic),)):
                    out.append((OBS_DIM_MEMORY if m else OBS_DIM) + (PLAN_DIM if p else 0) + (MEGA_DIM if g else 0)
                               + (TACTIC_DIM if t else 0))
    return tuple(out)


def has_names(obs_dim: int) -> bool:
    """¿La obs de este tamaño termina con el bloque de nombres? (los tamaños de las combinaciones no se repiten)."""
    return int(obs_dim) - NAMES_DIM in _bases()


def has_mega(obs_dim: int) -> bool:
    """¿La obs lleva el bloque de potencial Mega (§4.56)?"""
    d = int(obs_dim) - (NAMES_DIM if has_names(obs_dim) else 0)
    return d in _bases(True)


def has_tactic(obs_dim: int) -> bool:
    """¿La obs lleva el bloque táctico (§4.69)?"""
    d = int(obs_dim) - (NAMES_DIM if has_names(obs_dim) else 0)
    return d in _bases(tactic=True)


def obs_dim_for(series_memory: bool = False, plan: bool = False, names: bool = False, mega: bool = False,
                tactic: bool = False) -> int:
    """Dimensión de la obs de combate: ``OBS_DIM`` o ``OBS_DIM + MEM_DIM`` con memoria de serie (+ ``PLAN_DIM``)
    (+ ``MEGA_DIM``) (+ ``TACTIC_DIM``) (+ ``NAMES_DIM``)."""
    return ((OBS_DIM_MEMORY if series_memory else OBS_DIM) + (PLAN_DIM if plan else 0)
            + (MEGA_DIM if mega else 0) + (TACTIC_DIM if tactic else 0) + (NAMES_DIM if names else 0))

# Canonical party slots
PARTY_ORDER = (
    'self_active_1',
    'self_active_2',
    'self_bench_1',
    'self_bench_2',
    'foe_active_1',
    'foe_active_2',
    'foe_bench_1',
    'foe_bench_2',
)
N_PARTY_SLOTS = 8

# Reward Candidate 2 weights
W_WIN = 1.0
W_LOSS = 1.0
W_FAINT = 0.15
W_HP = 0.05
C2_TIE_PENALTY = -0.25
R_CLIP_LO = -1.30
R_CLIP_HI = 1.40

# BD
BD_MIN_TURNS = 4

# Action space v2 (per slot, rl_env_spec v1.18)
# 0-15:  move i (0-3) × target t (0-3)  [foe_a, foe_b, ally, self/field]
# 16-31: MEGA + move i × target t (megaevolucionar SIEMPRE va con un movimiento;
#        nunca con un cambio). El agente aprende cuándo megaevolucionar y con qué.
#        (v1: un único id 21 = mega + movimiento 0 → no podía elegir el movimiento.)
# 32-35: hard switch bench index 0-3
# 36:    pass
# 37:    tera (ActionSpec reserved). Reg M-C: always masked off —
#        see showdown.format_rules.TERASTALLIZATION_ENABLED.
# 38-39: reserved
N_MOVE_SLOTS = 4
N_TARGETS = 4  # foe_a, foe_b, ally, self_or_field
N_SWITCH_SLOTS = 4
N_MOVE_ACTIONS = N_MOVE_SLOTS * N_TARGETS  # 16
MEGA_BASE = N_MOVE_ACTIONS  # 16
SWITCH_BASE = MEGA_BASE + N_MOVE_ACTIONS  # 32
PASS_ID = SWITCH_BASE + N_SWITCH_SLOTS  # 36
TERA_ID = PASS_ID + 1  # 37
RESERVED_ID = PASS_ID + 2  # 38
SLOT_ACTION_N = PASS_ID + 4  # 40
JOINT_ACTION_N = SLOT_ACTION_N * SLOT_ACTION_N  # 1600 (DDQNSpec)
MEGA_ID = MEGA_BASE  # compat: primer id mega (mega + movimiento 0 → rival A)

ILLEGAL_LOGIT = -1.0e9

# Pivot moves (count as offensive for BD1, not hard switches for BD2)
PIVOT_MOVES = frozenset({
    'uturn', 'voltswitch', 'flipturn', 'partingshot', 'teleport',
    'batonpass', 'shedtail',
})

STATUS_PROTECT_SETUP = frozenset({
    'protect', 'detect', 'spikyshield', 'banefulbunker', 'kingsshield',
    'silktrap', 'obstruct', 'wideguard', 'quickguard', 'craftyshield',
    'substitute', 'willowisp', 'thunderwave', 'toxic', 'stunspore',
    'glare', 'spore', 'sleeppowder', 'sing', 'hypnosis', 'yawn',
    'swagger', 'flatter', 'partingshot',  # partingshot also pivot — offensive wins in classify
    'tailwind', 'trickroom', 'reflect', 'lightscreen', 'auroraveil',
    'sunnyday', 'raindance', 'sandstorm', 'snowscape', 'hail',
    'electricterrain', 'grassyterrain', 'mistyterrain', 'psychicterrain',
    'swordsdance', 'nastyplot', 'calmmind', 'dragondance', 'quiverdance',
    'bulkup', 'irondefense', 'amnesia', 'agility', 'rockpolish',
    'helpinghand', 'coaching', 'decorate', 'aromaticmist',
})

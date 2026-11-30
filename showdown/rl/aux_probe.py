"""Sonda de la tarea auxiliar de la fase 3 (protocolo §4.24, H-M1): ¿la red usa la memoria de serie?

El acierto auxiliar del entrenamiento mezcla partidas y turnos. Dentro de una partida el rival va mostrando sus
Pokémon, así que «qué trajo» se puede adivinar sin la memoria. Esta sonda separa:

- **partida 1** frente a **partidas 2–3** de la serie (la memoria solo tiene información desde la partida 2);
- **primera decisión** de la partida (solo se ven los 2 que abrieron y la hoja abierta) frente a todas;
- **traído, oculto**: bloques rivales que aún no aparecieron en combate (lo que el campo no revela). Es la medida
  limpia: en la primera decisión, la respuesta solo puede salir de la hoja abierta o de la memoria.

Cada bucket guarda aciertos (umbral 0,5), n, positivos (para la tasa base de la clase mayoritaria) y Brier.

    probe = AuxProbe(agent, kind)               # None si el checkpoint no tiene cabeza auxiliar
    probe.step(obs, snap, first=...)            # en cada decisión
    probe.end_game(battle, partida)             # al terminar la partida (etiquetas desde el protocolo)
    probe.summary()                             # {'1': {...}, '2-3': {...}}
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from showdown.rl.aux_targets import N_SLOTS, labels_from_battle

KINDS = ('traido_oculto', 'traido', 'abrio')
MOMENTS = ('primera', 'todas')


def bucket_of(partida: int) -> str:
    return '1' if int(partida) <= 1 else '2-3'


def slot_info(snap) -> List[Tuple[str, bool]]:
    """[(especie clave, visto en combate)] de los 6 bloques rivales ('' = vacío), en el orden de la obs."""
    from showdown.rl.observation import _foe_slots
    from showdown.rl.series_memory import species_key
    try:
        foes = _foe_slots(snap.foe)
    except Exception:
        return [('', False)] * N_SLOTS
    return [(species_key(m.display_species()), bool(getattr(m, 'seen', True))) if m is not None else ('', False)
            for m in foes]


def aux_probs(agent, kind: str, obs) -> Optional[np.ndarray]:
    """Probabilidades (sigmoide) de las 12 salidas auxiliares, o None si la red no tiene cabeza auxiliar."""
    import torch
    net = agent.net if kind == 'ppo' else agent.online
    if net is None or getattr(net, 'aux', None) is None:
        return None
    net.eval()
    with torch.no_grad():
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=next(net.parameters()).device).unsqueeze(0)
        z = net.aux(net.features(x)) if kind == 'ppo' else net.aux_logits(x)
        return torch.sigmoid(z).squeeze(0).cpu().numpy()


class Tally:
    """Acumula por (bucket de partida, momento, tipo)."""

    def __init__(self):
        self.c: Dict[Tuple[str, str, str], Dict[str, float]] = defaultdict(
            lambda: {'n': 0.0, 'aciertos': 0.0, 'positivos': 0.0, 'brier': 0.0})

    def add(self, bucket: str, moment: str, kind: str, p: float, y: int) -> None:
        d = self.c[(bucket, moment, kind)]
        d['n'] += 1
        d['aciertos'] += float((p >= 0.5) == bool(y))
        d['positivos'] += float(y)
        d['brier'] += (float(p) - float(y)) ** 2

    def merge(self, other: 'Tally') -> None:
        for k, d in other.c.items():
            for f, v in d.items():
                self.c[k][f] += v

    def summary(self) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
        out: Dict[str, Dict] = {}
        for (b, m, k), d in sorted(self.c.items()):
            out.setdefault(b, {}).setdefault(m, {})[k] = dict(d)
        return out


def score_steps(steps: Sequence[Tuple[np.ndarray, List[Tuple[str, bool]], bool]],
                labels: Dict[str, Tuple[int, int]], bucket: str, tally: Tally) -> None:
    """Puntúa los pasos de una partida terminada. ``steps`` = [(probs[12], slot_info, es_primera_decisión)]."""
    for probs, info, first in steps:
        moments = MOMENTS if first else ('todas',)
        for j, (sp, seen) in enumerate(info[:N_SLOTS]):
            if not sp:
                continue
            b, l = labels.get(sp, (0, 0))
            for m in moments:
                tally.add(bucket, m, 'traido', float(probs[j]), b)
                tally.add(bucket, m, 'abrio', float(probs[N_SLOTS + j]), l)
                if not seen:
                    tally.add(bucket, m, 'traido_oculto', float(probs[j]), b)


class AuxProbe:
    def __init__(self, agent, kind: str):
        self.agent, self.kind = agent, kind
        self.tally = Tally()
        self.by_foe: Dict[str, Tally] = defaultdict(Tally)
        self._steps: List[Tuple[np.ndarray, List[Tuple[str, bool]], bool]] = []

    @classmethod
    def maybe(cls, agent, kind: str) -> Optional['AuxProbe']:
        net = agent.net if kind == 'ppo' else agent.online
        return cls(agent, kind) if net is not None and getattr(net, 'aux', None) is not None else None

    def step(self, obs, snap, *, first: bool) -> None:
        p = aux_probs(self.agent, self.kind, obs)
        if p is not None:
            self._steps.append((p, slot_info(snap), bool(first)))

    def end_game(self, battle, partida: int, foe: str = '') -> Optional[Dict]:
        """Puntúa la partida; devuelve su resumen (o None si no hay etiquetas)."""
        steps, self._steps = self._steps, []
        labels = labels_from_battle(battle)
        if not labels or not steps:
            return None
        g = Tally()
        score_steps(steps, labels, bucket_of(partida), g)
        self.tally.merge(g)
        self.by_foe[foe].merge(g)
        return g.summary()

    def summary(self) -> Dict:
        return {'total': self.tally.summary(), 'por_rival': {f: t.summary() for f, t in self.by_foe.items()}}

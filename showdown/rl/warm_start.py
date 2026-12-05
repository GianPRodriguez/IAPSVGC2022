"""Arranque en caliente con ampliación de la entrada (PPO v3 / DDQN v2, protocolo §4.16).

La memoria de serie añade ``MEM_DIM`` features al final de la obs. El codificador estructurado las pasa
como segmento crudo al final de su salida, así que solo crece la entrada de la primera capa del torso
(PPO ``fc1``, DDQN ``net.0``). ``expand_state_dict`` copia todos los pesos del checkpoint de origen y, en
esas capas, rellena las columnas nuevas (las últimas) con **cero**: la red ampliada calcula exactamente
lo mismo que la de origen hasta que el entrenamiento mueva esos pesos.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple


def expand_state_dict(src: Dict, dst: Dict, *, first_layers: Sequence[str],
                      new_prefixes: Sequence[str] = ()) -> Tuple[Dict, Dict[str, object]]:
    """Devuelve (state_dict para ``dst``, resumen). Falla si algo que no es primera capa no encaja.

    ``new_prefixes`` (fase 3, §4.24): claves del destino que el origen no tiene y se quedan con su inicialización
    (p. ej. la cabeza auxiliar ``aux.``). No cambian la política ni el valor de la red de origen."""
    import torch

    out = {}
    expanded, copied, fresh = [], 0, []
    for k, v_dst in dst.items():
        if k not in src and any(k.startswith(p) for p in new_prefixes):
            out[k] = v_dst.detach().clone()
            fresh.append(k)
            continue
        if k not in src:
            raise KeyError(f'arranque en caliente: falta {k!r} en el checkpoint de origen')
        v_src = src[k]
        if tuple(v_src.shape) == tuple(v_dst.shape):
            out[k] = v_src.detach().clone().to(dtype=v_dst.dtype)
            copied += 1
            continue
        if k in first_layers and v_src.dim() == 2 and v_dst.dim() == 2 \
                and v_src.shape[0] == v_dst.shape[0] and v_src.shape[1] < v_dst.shape[1]:
            w = torch.zeros_like(v_dst)
            w[:, :v_src.shape[1]] = v_src.to(dtype=v_dst.dtype)
            out[k] = w
            expanded.append(f'{k}: {tuple(v_src.shape)} -> {tuple(v_dst.shape)} (columnas nuevas en 0)')
            continue
        raise ValueError(f'arranque en caliente: {k!r} no encaja {tuple(v_src.shape)} -> {tuple(v_dst.shape)}')
    extra = sorted(set(src) - set(dst))
    if extra:
        raise KeyError(f'arranque en caliente: el origen tiene claves que el destino no: {extra[:5]}')
    info = {'copiados': copied, 'ampliados': expanded}
    if fresh:
        info['nuevas'] = fresh
    return out, info


# Índices de los contadores de turnos en el bloque de campo (observation._field_block): clima, terreno, trick room,
# tailwind propio y rival.
FIELD_TURN_IDX = (5, 11, 13, 15, 17)


def field_turn_columns(encoder) -> list:
    """Columnas de la primera capa del torso que reciben los contadores de turnos (segmento crudo del codificador)."""
    from showdown.rl.observation import obs_layout
    f0 = obs_layout()['field'][0]
    raw = list(getattr(encoder, 'raw', ()) or ())
    if not raw:  # codificador plano: la entrada es la obs tal cual
        return [f0 + k for k in FIELD_TURN_IDX]
    groups_out = int(encoder.out_dim) - sum(b - a for a, b in raw)
    cols, acc = [], groups_out
    for a, b in raw:
        for k in FIELD_TURN_IDX:
            if a <= f0 + k < b:
                cols.append(acc + (f0 + k - a))
        acc += b - a
    return cols


def zero_field_turn_columns(agent) -> int:
    """Pone en 0 las columnas de turnos de la primera capa (PPO ``fc1``; DDQN ``net.0``, online y objetivo)."""
    import torch
    nets = []
    if getattr(agent, 'net', None) is not None:
        nets.append((agent.net, agent.net.fc1))
    for name in ('online', 'target'):
        n = getattr(agent, name, None)
        if n is not None:
            nets.append((n, n.net[0]))
    total = 0
    with torch.no_grad():
        for net, layer in nets:
            cols = field_turn_columns(net.encoder)
            layer.weight[:, cols] = 0.0
            total += len(cols)
    return total

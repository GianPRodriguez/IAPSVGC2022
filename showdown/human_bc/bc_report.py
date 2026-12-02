"""Informe y selección del BC (protocolo §4.26): compara las variantes y elige la de menor NLL en validación.

    python -m showdown.human_bc.bc_report <runs_dir> <salida.md> <variante> [<variante> ...]

Copia el checkpoint elegido a ``<runs_dir>/elegido/bc.pt`` (con su ``train_meta.json``) y escribe la decisión.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')


def pct(x) -> str:
    return f'{100 * float(x):.1f} %'


def load(runs: Path, names: List[str]) -> Dict[str, dict]:
    out = {}
    for n in names:
        f = runs / n / 'bc_result.json'
        if f.exists():
            out[n] = json.loads(f.read_text(encoding='utf-8'))
    return out


def select(res: Dict[str, dict]) -> str:
    """Regla pre-registrada: menor NLL en validación (jugadores no vistos)."""
    return min(res, key=lambda n: res[n]['val']['nll'])


def build(runs: Path, names: List[str]) -> str:
    res = load(runs, names)
    if not res:
        return '# BC: sin resultados\n'
    best = select(res)
    L = ['# Baseline 5 (BC): entrenamiento y validación fuera de línea', '',
         'Regla de selección (§4.26): menor NLL en validación. Prueba = jugadores que no aparecen ni en '
         'entrenamiento ni en validación.', '',
         '| Variante | Arranque | Rating mín. (entrenamiento) | Muestras train | Mejor época | NLL val | NLL prueba | '
         'Top-1 prueba | Top-3 prueba | Azar (legales) |', '|---|---|---|---|---|---|---|---|---|---|']
    for n, r in res.items():
        t = r['test']
        L.append(f"| {'**' + n + '**' if n == best else n} | {Path(r['init']).parent.name if r['init'] != 'cero' else 'cero'} | "
                 f"{r['min_rating']} | {r['n']['train']} | {r['mejor_epoca']} | {r['val']['nll']:.3f} | {t['nll']:.3f} | "
                 f"{pct(t['top1'])} | {pct(t['top3'])} | {pct(t['azar'])} |")
    r = res[best]
    t = r['test']
    L += ['', f'**Elegida: {best}.**', '', '## Detalle de la elegida en prueba', '',
          '| Grupo | n (slots) | Top-1 | Top-3 | Azar | NLL |', '|---|---|---|---|---|---|',
          f"| slot 1 | {t['n_s0']:.0f} | {pct(t['top1_s0'])} | {pct(t['top3_s0'])} | {pct(t['azar_s0'])} | {t['nll_s0']:.3f} |",
          f"| slot 2 | {t['n_s1']:.0f} | {pct(t['top1_s1'])} | {pct(t['top3_s1'])} | {pct(t['azar_s1'])} | {t['nll_s1']:.3f} |"]
    for g in [f'tipo={x}' for x in ('turno', 'forzado')] + [f'clase={c}' for c in CLASSES]:
        if g in t:
            x = t[g]
            L.append(f"| {g} | {x['n']:.0f} | {pct(x['top1'])} | {pct(x['top3'])} | {pct(x['azar'])} | {x['nll']:.3f} |")
    if 'test_ppo_v4' in r:
        p = r['test_ppo_v4']
        L += ['', '## ¿Qué tan «humano» juega PPO v4? (mismo conjunto de prueba)', '',
              '| Modelo | Top-1 | Top-3 | NLL |', '|---|---|---|---|',
              f"| BC elegido | {pct(t['top1'])} | {pct(t['top3'])} | {t['nll']:.3f} |",
              f"| PPO v4 | {pct(p['top1'])} | {pct(p['top3'])} | {p['nll']:.3f} |"]
    L += ['', f"Jugadores: entrenamiento {r['jugadores']['train']}, validación {r['jugadores']['val']}, "
              f"prueba {r['jugadores']['test']}.", '',
          'Pendiente (validación en vivo, después de integrar el BC como rival): hábitos (Protect, cambios), '
          'activación del plan frente a las personas y PPO v4 contra el BC por arquetipo.']
    dst = runs / 'elegido'
    dst.mkdir(parents=True, exist_ok=True)
    for f in ('bc.pt', 'train_meta.json', 'bc_result.json'):
        if (runs / best / f).exists():
            shutil.copy2(runs / best / f, dst / f)
    (dst / 'ELEGIDO.txt').write_text(best + '\n', encoding='utf-8')
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    runs, out, names = Path(argv[0]).expanduser(), Path(argv[1]).expanduser(), argv[2:]
    txt = build(runs, names)
    out.write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())

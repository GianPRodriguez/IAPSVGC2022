"""Une conjuntos de imitación (M-C + M-D) sin copiar los fragmentos (docs/human_bc_spec.md 0.43).

El conjunto M-D se convierte aparte (``CHAMPIONS_DEX=md`` en el motor M-D) porque el conversor debe usar las reglas de
cada regulación. Esta herramienta arma un directorio con enlaces simbólicos a los ``turnos_NNN.npz`` de cada fuente,
renumerados en orden, y concatena los ``preview.jsonl.gz`` (gzip de varios miembros: Python los lee seguidos). Cada
fragmento ya trae su columna ``reg`` (0 = M-C, 1 = M-D) y sus jugadores por nombre anónimo, así que no hay que
reescribir nada. El rating M-D se lleva a la escala M-C por percentil al cargar (``train_bc.map_md_ratings``).

    python -m showdown.human_bc.merge_datasets --out ~/iapsvgc_data/human_bc_dataset_mcmd \
        ~/iapsvgc_data/human_bc_dataset_plan ~/iapsvgc_data/human_bc_dataset_plan_md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path


def merge(out: Path, sources: list) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(out / 'turnos_*.npz')):
        os.unlink(f)
    info = {'fuentes': [], 'fragmentos': 0}
    k = 0
    with open(out / 'preview.jsonl.gz', 'wb') as pv:
        for src in sources:
            src = Path(src).resolve()
            shards = sorted(glob.glob(str(src / 'turnos_*.npz')))
            if not shards:
                raise FileNotFoundError(f'sin fragmentos turnos_*.npz en {src}')
            first = k
            for f in shards:
                os.symlink(os.path.realpath(f), out / f'turnos_{k:03d}.npz')
                k += 1
            p = src / 'preview.jsonl.gz'
            if p.is_file():
                with open(p, 'rb') as g:
                    shutil.copyfileobj(g, pv)
            info['fuentes'].append({'dir': str(src), 'fragmentos': [first, k - 1],
                                    'preview': p.is_file()})
    info['fragmentos'] = k
    (out / 'merge_info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('sources', nargs='+')
    a = ap.parse_args(argv)
    info = merge(Path(os.path.expanduser(a.out)), [os.path.expanduser(s) for s in a.sources])
    print(json.dumps(info, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())

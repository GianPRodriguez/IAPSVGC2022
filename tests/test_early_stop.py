"""Parada temprana de las corridas de F (protocolo §4.74)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from showdown.rl import f_bc_report as F
from showdown.rl.qd_ppo import ijk_corte_report as R

REPO = Path(__file__).resolve().parents[1]


def _diag(root, seed, arms, only_md=False):
    """arms = {brazo: puntos de cada 8 que gana además de las impares (negativo: que pierde)}."""
    d = root / f's{seed}' / 'diag'
    d.mkdir(parents=True, exist_ok=True)
    for arm, k in {'ctl': 0, **arms}.items():
        def w(name, foes):
            def win(i):
                return (i % 2 == 1 and not (k < 0 and i % 8 < -2 * k)) or (k > 0 and i % 8 < 2 * k)
            p = [{'rival': f, 'g': i, 'res': 'win' if win(i) else 'loss'} for f in foes for i in range(80)]
            (d / f'{name}.json').write_text(json.dumps({'partidas': p, 'por_rival': {f: {} for f in foes}}))
        for c in R.CLASSES:
            w(f'n2amd_{arm}_{R.slug(c)}', R.UNSEEN)
            if not only_md:
                w(f'n2a_{arm}_{R.slug(c)}', R.UNSEEN)
        if not only_md:
            w(f'n2b_{arm}', R.NI_FOES)
        s = root / f's{seed}' / arm
        s.mkdir(exist_ok=True)
        (s / 'summary.json').write_text(json.dumps({'reeval': [{'score': seed}]}))


def test_sigue_solo_si_gana_mas_que_el_control(tmp_path):
    _diag(tmp_path, 0, {'g99': 1, 'fin': 1}, only_md=True)
    _diag(tmp_path, 1, {'g99': 1, 'fin': -1}, only_md=True)
    md, d = F.look(tmp_path, ('g99', 'fin'))
    assert d['siguen'] == ['g99']                          # fin empata en promedio: no supera al control
    assert d['brazos']['fin']['diff'] == pytest.approx(0) and d['brazos']['g99']['n'] == 960
    assert '| fin |' in md and 'no |' in md


def test_revision_exige_las_dos_semillas(tmp_path):
    _diag(tmp_path, 0, {'liga': 1}, only_md=True)
    with pytest.raises(FileNotFoundError):
        F.look(tmp_path, ('liga',))


@pytest.mark.parametrize('arm', ['liga', 'tac', 'g99,fin'])
def test_todos_parados_deja_el_mismo_f(tmp_path, arm):
    for s in (0, 1):
        _diag(tmp_path, s, {a: -1 for a in arm.split(',')}, only_md=True)
    assert F.main(['vistazo', str(tmp_path), arm]) == 0 and F.main([str(tmp_path), arm, '']) == 0
    d = json.loads((tmp_path / 'f_bc.json').read_text(encoding='utf-8'))
    assert d['parada'] and not d['adopta'] and d['R-FB1'] is False
    assert F.next_env(tmp_path, arm, 'viejo.pt', 'bcmd') == 'F_CK=viejo.pt\nMOS=bcmd\n'


def test_no_se_puede_cerrar_como_parado_si_un_brazo_siguio(tmp_path):
    for s in (0, 1):
        _diag(tmp_path, s, {'liga': 1}, only_md=True)
    F.main(['vistazo', str(tmp_path), 'liga'])
    with pytest.raises(ValueError):
        F.main([str(tmp_path), 'liga', ''])


def test_un_brazo_parado_cuenta_en_holm(tmp_path):
    for s in F.SEEDS:
        _diag(tmp_path, s, {'g99': 1})
    md, d = F.build_many(tmp_path, ('g99', 'fin'), ('g99',))
    p = d['brazos']['g99']['mejora']['p']
    assert d['brazos']['g99']['p_holm'] == pytest.approx(min(1, 2 * p)) and d['parados'] == ['fin']
    assert d['adopta'] and d['brazo'] == 'g99' and 'parado en la revisión' in md
    F.main([str(tmp_path), 'g99,fin', 'g99'])
    env = F.next_env(tmp_path, 'g99,fin', 'viejo.pt', 'bcmd')
    assert 's2/g99/final.pt' in env and "F_RW='--gamma 0.99'" in env


def _bash():
    git = shutil.which('git')
    c = [Path(git).parents[1] / 'bin' / 'bash.exe'] if git and Path(git).suffix.lower() == '.exe' else []
    return next((str(x) for x in c if x.exists()), shutil.which('bash'))


@pytest.mark.skipif(_bash() is None, reason='sin bash')
@pytest.mark.parametrize('arm,siguen,parada,esperado', [
    ('liga', [], 1, 'T ctl0 T liga0 T ctl1 T liga1 E1:01:ctl liga V | fin ARM= TODOS=liga'),
    ('liga', ['liga'], 1, 'T ctl0 T liga0 T ctl1 T liga1 E1:01:ctl liga V T ctl2 T liga2 E0:012:ctl liga | fin ARM=liga TODOS=liga'),
    ('g99 fin', ['fin'], 1, 'T ctl0 T g990 T fin0 T ctl1 T g991 T fin1 E1:01:ctl g99 fin V T ctl2 T fin2 E0:012:ctl fin '
                            '| fin ARM=fin TODOS=g99 fin'),
    ('bch', [], 0, 'T ctl0 T bch0 T ctl1 T bch1 T ctl2 T bch2 E0:012:ctl bch | fin ARM=bch TODOS=bch')])
def test_flujo_de_la_cola(tmp_path, arm, siguen, parada, esperado):
    (tmp_path / 'vistazo.json').write_text(json.dumps({'siguen': siguen}))
    (tmp_path / 'cola.sh').write_text('''set -u
OUT=.; SEEDS=(0 1 2); T_EXTRA=1; PARADA=%d; ARM='%s'
log() { :; }
finish() { echo "FINISH $2"; exit 1; }
train_arm() { printf 'T %%s%%s ' "$1" "$2"; mkdir -p "$3"; touch "$3/final.pt"; }
finish_eval() { printf 'E%%s:%%s:ctl %%s ' "$SOLO_MD" "$(IFS=; echo "${EV_SEEDS[*]}")" "$ARM"; }
python() { if [ "$1" = -m ]; then touch v; else command python "$@"; fi; }
source "$1"
entrena_y_evalua
[ -e v ] && printf 'V '
echo "| fin ARM=$ARM TODOS=$ARM_TODOS"
''' % (parada, arm), encoding='utf-8', newline='\n')
    r = subprocess.run([_bash(), 'cola.sh', (REPO / 'scripts/server/f_parada.sh').as_posix()], cwd=tmp_path, capture_output=True,
                       text=True, encoding='utf-8', timeout=60)
    limpio = lambda t: t.replace('V ', '').split()   # noqa: E731  (la revisión se comprueba con el archivo v)
    assert r.returncode == 0 and limpio(r.stdout) == limpio(esperado), r.stdout + r.stderr
    assert (tmp_path / 'v').exists() == bool(parada)

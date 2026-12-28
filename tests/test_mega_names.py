"""Nombres de Tatsugiri y Megas cuyo nombre no es «especie-Mega»."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CASES = {('Tatsugiri', 'Tatsugirinite'): 'tatsugiri-curly-mega', ('Tatsugiri-Droopy', 'Tatsugirinite'): 'tatsugiri-droopy-mega',
         ('Tatsugiri-Stretchy', 'Tatsugirinite'): 'tatsugiri-stretchy-mega', ('Garchomp', 'Garchompite Z'): 'garchomp-mega-z',
         ('Garchomp', 'Garchompite'): 'garchomp-mega', ('Lucario', 'Lucarionite Z'): 'lucario-mega-z',
         ('Absol', 'Absolite Z'): 'absol-mega-z', ('Meganium', 'Meganiumite'): 'meganium-mega',
         ('Raichu', 'Raichunite Y'): 'raichu-mega-y', ('Salamence', 'Salamencite'): 'salamence-mega',
         ('Floette-Eternal', 'Floettite'): 'floette-mega', ('Tatsugiri', 'Choice Scarf'): None, ('Snorlax', 'Eviolite'): None,
         ('Salamence-Mega', 'Salamencite'): None, ('Meganium-Mega', 'Meganiumite'): None}
CODE = '''
import json, sys
from showdown.battle_bots.greedy_solo.greedy import _resolve_mega_forme as f, _norm_abi
from showdown.rl.team_preview_obs import _dex
from API.PokemonData import has_pkmn_info
r = [f(s, i) for s, i in json.load(sys.stdin)]
bad = [(b, i, m) for i, it in _dex()['items'].items() for b, m in (it.get('megaStone') or {}).items()
       if has_pkmn_info(b) and has_pkmn_info(m) and _norm_abi(f(b, i)) != _norm_abi(m)]
print(json.dumps([r, bad]))
'''


def test_cada_piedra_da_su_mega_en_reg_md():
    env = {**os.environ, 'CHAMPIONS_DEX': 'md', 'PREVIEW_VOCAB': 'md2', 'PYTHONIOENCODING': 'utf-8'}
    p = subprocess.run([sys.executable, '-c', CODE], cwd=REPO, env=env, input=json.dumps(list(CASES)), capture_output=True, text=True,
                       encoding='utf-8', timeout=120)
    assert p.returncode == 0, p.stderr[-800:]
    r, bad = json.loads(p.stdout.splitlines()[-1])
    assert dict(zip(CASES, r)) == CASES and bad == []


@pytest.mark.parametrize('raw', ['Tatsugiri Curly', 'Mega Tatsugiri Curly', 'Tatsugiri-Curly', 'Tatsugiri Curly Mega'])
def test_el_recolector_usa_el_nombre_de_showdown(raw):
    from showdown.inference_sim.pool_v3 import known_species
    from showdown.inference_sim.scrape_metavgc import clean_species
    assert clean_species(raw) == 'Tatsugiri' and known_species('Tatsugiri') and not known_species('Tatsugiri Curly')
    assert clean_species('Tatsugiri Droopy') and known_species(clean_species('Tatsugiri-Droopy'))


def test_estadisticas_y_creencias_de_la_forma_base():
    from API.PokemonData import getPkmnInfo
    from showdown.stat_inference import normalize_species
    assert getPkmnInfo('Tatsugiri Curly') == getPkmnInfo('Tatsugiri') is not None
    assert getPkmnInfo('Tatsugiri-Curly-Mega')[2:] != getPkmnInfo('Tatsugiri')[2:]
    assert normalize_species('Tatsugiri-Curly-Mega') == 'tatsugiri'

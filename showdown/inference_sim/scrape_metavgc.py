"""Scrape MetaVGC Reg M-C (default) or Reg M-D (``--reg md``) teams into TeamMeta JSON.

M-D goes to its own file (``metavgc_regmd_teams.json``); the M-C pool is not touched. With ``--reg md`` the teams whose
content is already in the M-C pool are skipped (M-C teams stay valid in M-D)."""
from __future__ import annotations

import json
import re
import time
import urllib.request
from html import unescape
from pathlib import Path
from typing import Dict, List, Optional, Set

UA = {'User-Agent': 'Mozilla/5.0 (compatible; IAPSVGC-inference-sim/1.0)'}
_HERE = Path(__file__).resolve().parent
REGS = {
    'mc': {'out': 'metavgc_regmc_teams.json', 'format': 'pokemonchampions-regc', 'featured': 'regulation-mc',
           'slugs': ('regulation-m-c', 'reg-m-c', 'reg-mc', 'regulation-mc', 'champions-reg-m-c', 'champions-reg')},
    'md': {'out': 'metavgc_regmd_teams.json', 'format': 'pokemonchampions-regd', 'featured': 'regulation-md',
           'slugs': ('regulation-m-d', 'reg-m-d', 'reg-md', 'regulation-md', 'champions-reg-m-d')},
}
REG = 'mc'
OUT = _HERE / REGS['mc']['out']


# MetaVGC etiqueta como ``pokemonchampions-regd`` equipos de torneos jugados en M-C (p. ej. regionales de 2027 que
# se cargaron después del cambio de regulación; medido el 06-12-2026: 534 de Las Vegas, todos legales en M-C y ninguno
# con contenido exclusivo de M-D). En M-D se exige además que el torneo diga M-D en el título o el slug.
_MD_EVIDENCE = re.compile(r'reg(?:ulation)?[\s._-]*m[\s._-]*d(?![a-z])', re.I)


def has_reg_evidence(team: dict) -> bool:
    """M-C: siempre. M-D: el título o el slug del torneo nombra la regulación (Reg M-D, REG MD, regulation-m-d…)."""
    if REG == 'mc':
        return True
    return bool(_MD_EVIDENCE.search(f"{team.get('name') or ''} {team.get('slug') or ''}"))


def set_reg(reg: str) -> None:
    """Selecciona la regulación (``mc`` o ``md``): archivo de salida, formato y slugs aceptados."""
    global REG, OUT
    if reg not in REGS:
        raise ValueError(f'reg {reg!r}: usar {sorted(REGS)}')
    REG, OUT = reg, _HERE / REGS[reg]['out']
BASE = 'https://metavgc.com'

SPECIES_MAP = {
    'tatsugiri curly': 'Tatsugiri',   # forma base: ni Showdown ni poke-env la nombran 'Curly'
    'tatsugiri-curly': 'Tatsugiri',
    'floette': 'Floette-Eternal',
    'floette mega': 'Floette-Eternal',
    'floette eternal': 'Floette-Eternal',
    'floette-eternal': 'Floette-Eternal',
    'basculegion male': 'Basculegion',
    'basculegion-male': 'Basculegion',
    'basculegion-m': 'Basculegion',
    'basculegionm': 'Basculegion',
    'basculegion female': 'Basculegion-F',
    'basculegion-female': 'Basculegion-F',
    'meowstic female': 'Meowstic-F',
    'meowstic-female': 'Meowstic-F',
    'meowstic male': 'Meowstic',
    'indeedee female': 'Indeedee-F',
    'indeedee-female': 'Indeedee-F',
    'indeedee male': 'Indeedee',
}


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode('utf-8', 'replace')


def parse_sp(text: str) -> Dict[str, int]:
    mapping = {
        'hp': 'hp', 'atk': 'atk', 'def': 'def', 'spa': 'spa', 'spd': 'spd', 'spe': 'spe',
    }
    out = {k: 0 for k in mapping}
    for num, name in re.findall(r'(\d+)\s*(HP|Atk|Def|SpA|SpD|Spe)', text, flags=re.I):
        out[mapping[name.lower()]] = int(num)
    return out


def clean_species(name: str) -> str:
    n = unescape(name or '').strip()
    n = re.sub(r'^Mega\s+', '', n, flags=re.I)
    n = re.sub(r'\s+Mega(?:-[XY])?$', '', n, flags=re.I)
    n = re.sub(r'\s+Mega\s+[XY]$', '', n, flags=re.I)
    n = n.replace('♂', '').replace('♀', '').strip()
    key = re.sub(r'\s+', ' ', n).lower()
    if key in SPECIES_MAP:
        return SPECIES_MAP[key]
    # compact key (Basculegion-M → basculegion-m / basculegionm)
    compact = re.sub(r'[^a-z0-9]+', '', key)
    dashed = key.replace(' ', '-')
    for cand in (dashed, compact, key):
        if cand in SPECIES_MAP:
            return SPECIES_MAP[cand]
    return n


def fix_regional_forme(species: str, ability: str, moves: List[str]) -> str:
    """MetaVGC nombra a veces solo "Arcanine" / "Ninetales" para las formas regionales.

    Se corrige cuando la habilidad o un movimiento solo existe en la forma regional.
    """
    sp = (species or '').strip()
    ab = (ability or '').strip().lower()
    mv = {re.sub(r'[^a-z]', '', (m or '').lower()) for m in moves or []}
    if sp.lower() == 'arcanine' and (ab == 'rock head' or 'headsmash' in mv):
        return 'Arcanine-Hisui'
    if sp.lower() == 'ninetales' and ab == 'snow warning':
        return 'Ninetales-Alola'
    return sp


def extract_mons_from_html(html: str) -> List[dict]:
    blocks = re.findall(
        r'<script type="application/ld\+json">(.*?)</script>', html, flags=re.S
    )
    members = []
    for block in blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        ent = data.get('mainEntity')
        if isinstance(ent, dict) and ent.get('@type') == 'SportsTeam':
            members = ent.get('member') or []
            if members:
                break
    mons: List[dict] = []
    for thing in members:
        if not isinstance(thing, dict):
            continue
        desc = thing.get('description') or ''
        if 'Ability:' not in desc or 'Item:' not in desc:
            continue
        name = clean_species(thing.get('name') or '')
        ability = re.search(r'Ability:\s*([^|]+)', desc)
        item = re.search(r'Item:\s*([^|]+)', desc)
        nature = re.search(r'Nature:\s*([^|]+)', desc)
        moves_m = re.search(r'Moves:\s*(.+)$', desc)
        moves = [m.strip() for m in (moves_m.group(1).split(',') if moves_m else []) if m.strip()]
        # Algunas fichas MetaVGC listan <4 moves en el JSON-LD (p.ej. Archaludon).
        if not name or not item or len(moves) < 1:
            continue
        name = fix_regional_forme(
            name, (ability.group(1) if ability else ''), moves,
        )
        mons.append({
            'species': name,
            'ability': (ability.group(1).strip() if ability else ''),
            'item': (item.group(1).strip() if item else ''),
            'nature': (nature.group(1).strip() if nature else 'Serious'),
            'moves': moves[:4],
        })
    return mons[:6]


def extract_evs(html: str) -> List[Dict[str, int]]:
    titles = re.findall(r'title="EVs:\s*([^"]+)"', html)
    return [parse_sp(t) for t in titles[:6]]


def extract_title(html: str, slug: str) -> str:
    m = re.search(r'<title>(.*?)</title>', html, flags=re.S | re.I)
    if m:
        t = unescape(re.sub(r'\s+', ' ', m.group(1))).strip()
        if '—' in t:
            t = t.split('—', 1)[-1].strip()
        return t[:140]
    return slug


_PAYLOAD_EVS = re.compile(r'"moves":(\[[^\]]*\]),"nature":"([^"]*)","evs":(\{[^}]*\}|null)')


def payload_evs(html: str) -> Dict[tuple, Dict[str, int]]:
    """(movimientos, naturaleza) -> reparto, de los datos que la página trae para sí misma. Sin los que faltan."""
    out: Dict[tuple, Dict[str, int]] = {}
    for mv, nat, ev in _PAYLOAD_EVS.findall(html.replace('\\"', '"')):
        try:
            sp, moves = json.loads(ev), json.loads(mv)
        except json.JSONDecodeError:
            continue
        if sp and sum(int(v or 0) for v in sp.values()) > 0:
            out.setdefault((_moves_key(moves), nat.strip().lower()),
                           {k: int(sp.get(k) or 0) for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')})
    return out


def _moves_key(moves) -> tuple:
    return tuple(sorted(re.sub(r'[^a-z0-9]', '', unescape(str(m)).lower()) for m in moves))


def _fill_missing_evs(mons: List[dict], html: str) -> Optional[List[Dict[str, int]]]:
    """La web no publica el reparto de algunos Pokémon. A esos se les pone el estándar (``convert.default_sp``), como a las
    hojas abiertas de las repeticiones. None si la página no trae ninguno."""
    found = payload_evs(html)
    rows = [found.get((_moves_key(m['moves']), m['nature'].strip().lower())) for m in mons]
    if not any(rows):
        return None
    from showdown.human_bc.convert import default_sp
    for m, r in zip(mons, rows):
        if r is None:
            m['sp_estimado'] = True
    return [r or default_sp(m['species'], m['nature'], m['moves']) for m, r in zip(mons, rows)]


def parse_team_page(url: str, html: str) -> Optional[dict]:
    slug = url.rstrip('/').split('/')[-1]
    mons = extract_mons_from_html(html)
    evs = extract_evs(html)
    if len(mons) < 6:
        return None
    if len(evs) < 6:   # el orden de los títulos no sirve si falta alguno: se empareja por movimientos y naturaleza
        evs = _fill_missing_evs(mons, html)
        if not evs:
            return None
    out_mons = []
    for mon, sp in zip(mons, evs):
        entry = {**mon, 'sp': sp}
        if entry['species'] == 'Basculegion':
            entry['gender'] = 'M'
        elif entry['species'] == 'Basculegion-F':
            entry['gender'] = 'F'
        out_mons.append(entry)
    return {
        'name': extract_title(html, slug),
        'source_url': url,
        'slug': slug,
        'mons': out_mons,
    }


_PAYLOAD_SLUG = re.compile(r'/teams/([a-z0-9][a-z0-9-]*-by-[a-z0-9_.-]+)')
_FORMAT_ID = re.compile(r'pokemonchampions-reg[a-z0-9]+')


def page_format_ids(html: str) -> Set[str]:
    """Ids de formato que la página declara (p.ej. pokemonchampions-regc)."""
    return set(_FORMAT_ID.findall(html))


def is_reg_mc_page(html: str, slug: str = '') -> bool:
    """Regulación activa (``REG``) si declara su id de formato (y ningún otro), o si el slug lo dice."""
    ids = page_format_ids(html)
    if ids:
        return ids == {REGS[REG]['format']}
    return is_reg_mc_slug(slug)


def team_signature(team: dict) -> str:
    """Huella por contenido: mismos Pokémon, objetos, naturalezas, movimientos y SP = mismo equipo."""
    mons = []
    for m in team.get('mons') or []:
        sp = m.get('sp') or {}
        mons.append((
            str(m.get('species', '')).lower(), str(m.get('item', '')).lower(),
            str(m.get('nature', '')).lower(), tuple(sorted(str(x).lower() for x in m.get('moves') or [])),
            tuple(sorted((k, int(v)) for k, v in sp.items())),
        ))
    return repr(sorted(mons))


def team_links_in(html: str) -> List[str]:
    out = []
    for slug in _PAYLOAD_SLUG.findall(html):
        out.append(BASE + '/teams/' + slug)
    for path in re.findall(r'href="(/teams/[^"#?]+)"', html):
        if path in ('/teams/finder', '/teams/tournaments', '/teams'):
            continue
        if '/featured/' in path:
            continue
        if path.count('/') < 2:
            continue
        out.append(BASE + path)
    return out


def is_reg_mc_slug(slug: str) -> bool:
    s = slug.lower()
    return any(x in s for x in REGS[REG]['slugs'])


def _safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'), flush=True)


def sitemap_team_urls() -> List[str]:
    """URLs de equipos del sitemap público (robots.txt lo permite), Reg M-C primero."""
    try:
        xml = fetch(BASE + '/sitemap.xml')
    except Exception as exc:
        _safe_print(f'sitemap fail {exc}')
        return []
    urls = re.findall(r'<loc>([^<]+)</loc>', xml)
    teams = [u for u in urls if '/teams/' in u and '-by-' in u.rsplit('/', 1)[-1]
             and '/pt/' not in u and '/es/' not in u]
    likely = [u for u in teams if is_reg_mc_slug(u.rsplit('/', 1)[-1])]
    rest = [u for u in teams if u not in set(likely)]
    return likely + rest


def _load_existing() -> List[dict]:
    if not OUT.is_file():
        return []
    try:
        raw = json.loads(OUT.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return []
    return raw if isinstance(raw, list) else []


def _seed_urls() -> List[str]:
    pokemon = [
        'salamence-mega', 'floette-mega', 'rillaboom', 'sneasler', 'gholdengo',
        'incineroar', 'raichu-mega-y', 'golisopod-mega', 'swampert-mega',
        'kingambit', 'archaludon', 'farigiraf', 'whimsicott', 'basculegion-male',
        'charizard-mega-y', 'gengar-mega', 'metagross-mega', 'lucario-mega',
        'tyranitar-mega', 'pelipper', 'indeedee-female', 'ursaluna', 'sinistcha',
        'arcanine-hisui', 'blaziken', 'meganium-mega', 'snorlax', 'grimmsnarl',
        'amoonguss', 'porygon2', 'heatran', 'landorus-therian', 'flutter-mane',
        'chien-pao', 'iron-hands', 'ogerpon-wellspring', 'urshifu-rapid-strike',
    ]
    seeds = [
        f'{BASE}/teams/featured/{REGS[REG]["featured"]}',
        f'{BASE}/teams/finder?format={REGS[REG]["format"]}',
        f'{BASE}/teams/tournaments',
    ]
    seeds.extend(f'{BASE}/pokemon/{slug}' for slug in pokemon)
    # Más semillas: una página por cada especie que ya aparece en el pool (y su forma mega).
    known = set(pokemon)
    for team in _load_existing():
        for mon in team.get('mons') or []:
            base = re.sub(r'[^a-z0-9]+', '-', str(mon.get('species', '')).lower()).strip('-')
            for slug in (base, base + '-mega'):
                if base and slug not in known:
                    known.add(slug)
                    seeds.append(f'{BASE}/pokemon/{slug}')
    featured_path = Path(__file__).resolve().parent / '_featured_urls.json'
    if featured_path.is_file():
        try:
            paths = json.loads(featured_path.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, OSError):
            paths = []
        for path in paths:
            if isinstance(path, str) and path.startswith('/teams/'):
                seeds.append(BASE + path)
    return seeds


def collect_and_parse(
    want: int = 20,
    crawl_cap: int = 80,
    *,
    skip_slugs: Optional[Set[str]] = None,
    skip_signatures: Optional[Set[str]] = None,
) -> List[dict]:
    skip = set(skip_slugs or ())
    content_sigs: Set[str] = set(skip_signatures or ())
    seeds = _seed_urls()
    teams: List[dict] = []
    errors: List[tuple] = []
    seen: Set[str] = set()
    queue: List[str] = []
    sigs: Set[str] = set(skip)
    # Featured list / featured page: aceptar aunque el slug no diga "reg-m-c".
    trusted: Set[str] = set()

    for seed in seeds:
        if '/teams/' in seed and '/featured/' not in seed and 'finder' not in seed:
            slug = seed.rstrip('/').split('/')[-1]
            if seed in seen or slug in skip:
                continue
            seen.add(seed)
            trusted.add(seed)
            queue.append(seed)
            continue
        try:
            html = fetch(seed)
        except Exception as exc:
            _safe_print(f'seed fail {seed} {exc}')
            continue
        for full in team_links_in(html):
            slug = full.rstrip('/').split('/')[-1]
            if full in seen or slug in skip:
                continue
            if '/teams/featured/' in seed or '/teams/tournaments' in seed or '-by-' in slug:
                trusted.add(full)  # el formato se verifica con la etiqueta de la propia página
            elif not is_reg_mc_slug(slug):
                continue
            seen.add(full)
            queue.append(full)

    if len(queue) < max(want * 3, 60):  # semillas agotadas: descubrir por el sitemap
        for full in sitemap_team_urls():
            slug = full.rstrip('/').split('/')[-1]
            if full in seen or slug in skip:
                continue
            seen.add(full)
            trusted.add(full)
            queue.append(full)
    _safe_print(f'seeds={len(seeds)} queued_after_seeds={len(queue)}')
    visited = 0
    while queue and len(teams) < want and visited < crawl_cap:
        url = queue.pop(0)
        visited += 1
        slug = url.rstrip('/').split('/')[-1]
        if slug in skip or slug in sigs:
            continue
        if url not in trusted and not is_reg_mc_slug(slug):
            continue
        try:
            html = fetch(url)
        except Exception as exc:
            errors.append((url, repr(exc)))
            continue
        for full in team_links_in(html):
            link_slug = full.rstrip('/').split('/')[-1]
            if full in seen or link_slug in skip:
                continue
            if '-by-' not in link_slug and not is_reg_mc_slug(link_slug):
                continue
            seen.add(full)
            trusted.add(full)
            queue.append(full)

        if not is_reg_mc_page(html, slug):
            errors.append((url, 'wrong format'))
            _safe_print(f'SKIP not Reg M-C {slug[:50]}')
            time.sleep(0.12)
            continue

        team = parse_team_page(url, html)
        if not team:
            errors.append((url, 'parse incomplete'))
            _safe_print(f'SKIP incomplete {slug[:60]}')
            time.sleep(0.12)
            continue
        if not has_reg_evidence(team):
            errors.append((url, 'sin evidencia de regulación'))
            _safe_print(f'SKIP sin evidencia {REG} {slug[:50]}')
            time.sleep(0.12)
            continue
        name_l = (team.get('name') or '').lower()
        if any(bad in name_l for bad in ('reg m-b', 'reg-mb', 'regulation m-b', 'reg m-a')):
            errors.append((url, 'wrong format'))
            _safe_print(f'SKIP wrong format {slug[:50]}')
            time.sleep(0.12)
            continue
        sig = team.get('slug') or team.get('source_url') or ''
        if sig in sigs:
            _safe_print(f'SKIP duplicate url {(team.get("name") or "")[:50]}')
            time.sleep(0.12)
            continue
        csig = team_signature(team)
        if csig in content_sigs:
            _safe_print(f'SKIP duplicate content {(team.get("name") or "")[:50]}')
            time.sleep(0.12)
            continue
        content_sigs.add(csig)
        sigs.add(sig)
        teams.append(team)
        _safe_print(f'OK [{len(teams)}/{want}] {team["name"]}')
        time.sleep(0.12)

    _safe_print(f'visited={visited} queued_left={len(queue)} errors={len(errors)}')
    for u, e in errors[:12]:
        _safe_print(f' err {e} {u.split("/")[-1][:50]}')
    return teams


def _fetch_retry(url: str, tries: int = 3, timeout: float = 180.0) -> str:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode('utf-8', 'replace')
        except Exception:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def append_from_sitemap(out: Path, *, workers: int = 3, cap: int = 0) -> dict:
    """Todos los equipos cuyo enlace nombra la regulación activa, según el índice del sitio (robots.txt lo permite).

    El recorrido por enlaces solo ve una parte: el 23-12-2026 dejó 53 equipos M-D de unos 2 600. Descarta los que ya están,
    por enlace y por contenido. Reanudable: lo visitado sin éxito queda en ``<out>.vistos.json``. Falla si no lee el índice."""
    from concurrent.futures import ThreadPoolExecutor
    xml = _fetch_retry(BASE + '/sitemap.xml')
    urls = [u for u in re.findall(r'<loc>([^<]+)</loc>', xml) if '/teams/' in u and '-by-' in u.rsplit('/', 1)[-1]
            and '/pt/' not in u and '/es/' not in u]
    slug = lambda u: u.rstrip('/').rsplit('/', 1)[-1]  # noqa: E731
    named = [u for u in dict.fromkeys(urls) if (_MD_EVIDENCE.search(slug(u)) if REG == 'md' else is_reg_mc_slug(slug(u)))]
    if not named:
        raise RuntimeError('el índice del sitio no trae equipos de la regulación')
    seen_path = Path(str(out) + '.vistos.json')
    seen = json.loads(seen_path.read_text(encoding='utf-8')) if seen_path.is_file() else {}
    teams = json.loads(out.read_text(encoding='utf-8')) if out.is_file() else []
    base = list(teams)
    if REG != 'mc':
        base += json.loads((_HERE / REGS['mc']['out']).read_text(encoding='utf-8'))
    have, sigs = {t.get('slug') for t in base}, {team_signature(t) for t in base}
    todo = [u for u in named if slug(u) not in have and slug(u) not in seen]
    todo = todo[:cap] if cap else todo
    rep = {'indice': len(urls), 'de_la_regulacion': len(named), 'por_ver': len(todo), 'nuevos': 0, 'errores': 0}

    def go(u):
        try:
            html = _fetch_retry(u, timeout=60)
        except Exception as exc:  # noqa: BLE001 - se vuelve a intentar en la próxima corrida
            return u, None, repr(exc)[:80]
        time.sleep(0.12)
        # El enlace ya nombra la regulación: basta con que la página la declare. Muchas citan además otra, por los
        # equipos parecidos que enlazan.
        ids = page_format_ids(html)
        if ids and REGS[REG]['format'] not in ids:
            return u, None, 'otro formato'
        t = parse_team_page(u, html)
        return u, t, '' if t else 'incompleto'

    def save():
        for p, x in ((out, teams), (seen_path, seen)):
            tmp = Path(str(p) + '.tmp')
            tmp.write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding='utf-8')
            tmp.replace(p)

    with ThreadPoolExecutor(workers) as ex:
        for i, (u, t, why) in enumerate(ex.map(go, todo), 1):
            if t is None:
                if why in ('otro formato', 'incompleto'):
                    seen[slug(u)] = why
                    rep[why] = rep.get(why, 0) + 1
                else:
                    rep['errores'] += 1
            elif team_signature(t) in sigs:
                seen[slug(u)] = 'repetido'
                rep['repetido'] = rep.get('repetido', 0) + 1
            else:
                sigs.add(team_signature(t))
                t['regulation'] = REG
                teams.append(t)
                rep['nuevos'] += 1
                rep['con_reparto_estimado'] = rep.get('con_reparto_estimado', 0) + any(m.get('sp_estimado') for m in t['mons'])
            if i % 200 == 0:
                save()
                _safe_print(f'[metavgc] {i}/{len(todo)} {rep}')
    save()
    rep['total'] = len(teams)
    _safe_print(f'[metavgc] fin {rep}')
    return rep


def append_new_teams(want_new: int = 100, crawl_cap: int = 400) -> List[dict]:
    """Descarga hasta want_new equipos nuevos y los fusiona en OUT."""
    existing = [t for t in _load_existing() if has_reg_evidence(t)]
    have = {t.get('slug') for t in existing if t.get('slug')}
    sigs = {team_signature(t) for t in existing}
    if REG != 'mc':  # no repetir equipos que ya están en el pool M-C
        mc = json.loads((_HERE / REGS['mc']['out']).read_text(encoding='utf-8'))
        have |= {t.get('slug') for t in mc if t.get('slug')}
        sigs |= {team_signature(t) for t in mc}
    _safe_print(f'reg={REG} existing={len(existing)} want_new={want_new}')
    added = collect_and_parse(want_new, crawl_cap=crawl_cap, skip_slugs=have, skip_signatures=sigs)
    for t in added:
        t['regulation'] = REG
    merged = existing + added
    OUT.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding='utf-8')
    _safe_print(f'Done added={len(added)} total={len(merged)} -> {OUT}')
    return added


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description='Scrape MetaVGC Reg M-C / M-D teams')
    parser.add_argument('--reg', choices=sorted(REGS), default='mc')
    parser.add_argument(
        '--append', type=int, default=0,
        help='Descargar N equipos nuevos y anexarlos al JSON existente',
    )
    parser.add_argument('--want', type=int, default=20, help='Reemplazo completo (sin --append)')
    parser.add_argument('--crawl-cap', type=int, default=400)
    args = parser.parse_args()
    set_reg(args.reg)
    if args.append > 0:
        append_new_teams(args.append, crawl_cap=args.crawl_cap)
        return
    teams = collect_and_parse(args.want, crawl_cap=args.crawl_cap)
    OUT.write_text(json.dumps(teams, indent=2, ensure_ascii=False), encoding='utf-8')
    _safe_print(f'Wrote {len(teams)} teams -> {OUT}')


if __name__ == '__main__':
    main()

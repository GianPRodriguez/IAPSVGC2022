// Nombres legales de un formato de Champions (especies, objetos, habilidades) según el validador de Showdown.
//
//   node scripts/export_legal_names.js [formato] [ruta_ps] > nombres.json
//
// Lo usa `team_preview_obs --build-vocab` con PREVIEW_VOCAB=md2 (docs/rl_env_spec.md v1.49). Las Mega no se listan: la
// hoja trae la forma base y la piedra; sus habilidades sí entran.
'use strict';
const path = require('path');
const { execSync } = require('child_process');
const format = process.argv[2] || 'gen9championsvgc2026regmd';
const psRoot = path.resolve(process.argv[3] || path.join(__dirname, '..', '..', 'pokemon-showdown'));
const { Dex, TeamValidator } = require(path.join(psRoot, 'dist', 'sim'));
if (!Dex.formats.get(format).exists) throw new Error(`formato desconocido: ${format}`);
const v = TeamValidator.get(format);
const dex = v.dex;
const species = [], abilities = new Set(), items = [];
// Forma solo estética (Vivillon, Alcremie…): mismos tipos, estadísticas y habilidades que la base, y sin Mega propia.
// Se agrupa con la base. Tatsugiri no entra aquí: cada forma tiene su Mega y cambia lo que sube Order Up.
const megasOf = s => dex.species.all().filter(m => m.isMega && !m.isNonstandard &&
  (m.battleOnly === s.name || [].concat(m.battleOnly || []).includes(s.name) || m.name === `${s.name}-Mega`)).length;
const sameAsBase = s => {
  const b = dex.species.get(s.baseSpecies);
  return b.id !== s.id && !b.isNonstandard && !megasOf(s) && !megasOf(b) &&
    ['types', 'baseStats', 'abilities'].every(k => JSON.stringify(b[k]) === JSON.stringify(s[k]));
};
const addAbilities = s => { for (const a of Object.values(s.abilities)) if (a) abilities.add(dex.toID(a)); };
for (const s of dex.species.all()) {
  if (!s.exists || s.isMega || s.battleOnly || s.isNonstandard) continue;
  const set = { species: s.name, name: s.name, ability: s.abilities['0'], moves: [], level: 50 };
  if (v.checkSpecies(set, s, s, {})) continue;
  if (!sameAsBase(s)) species.push(s.id);
  addAbilities(s);
  for (const f of s.otherFormes || []) {
    const m = dex.species.get(f);
    if (m.isMega && !m.isNonstandard) addAbilities(m);
  }
}
for (const i of dex.items.all()) {
  if (!i.exists || i.isNonstandard) continue;
  if (v.checkItem({ species: 'Rillaboom', item: i.name, ability: '', moves: [] }, i, {})) continue;
  items.push(i.id);
}
let ps_commit = null;
try { ps_commit = execSync('git rev-parse --short=9 HEAD', { cwd: psRoot }).toString().trim(); } catch (e) { /* sin git */ }
console.log(JSON.stringify({ format, ps_commit, species: species.sort(), items: items.sort(), abilities: [...abilities].sort() }));

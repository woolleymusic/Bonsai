// node tests/parity.js <bundle.json> <tau> <minKeep> <steps>  -> JSON on stdout
const fs = require('fs'), PV = require('../viewer/core.js');
const [, , path, tau, minKeep, steps] = process.argv;
const d = PV.decode(JSON.parse(fs.readFileSync(path)));
const out = { modes: {} };
for (const mode of ['layer_rank', 'global_score']) {
  const km = PV.keepMask(d, 'wanda', mode, +tau, +minKeep);
  out.modes[mode] = { kept: km.kept_particle_ids, reduction: km.projected_param_reduction, floor: km.floor_hit, layers: km.layers };
  const kmA = PV.keepMask(d, 'wanda', mode, +tau, +minKeep, 0.45);
  out.modes[mode + '_attn'] = { kept: kmA.kept_particle_ids, reduction: kmA.projected_param_reduction, floor: kmA.floor_hit, layers: kmA.layers };
}
const st = PV.makeState(d);
const { thr } = PV.groupThresholds(d, 'wanda', 'layer_rank', +tau, +minKeep);
PV.activation(d.scores.wanda.layer_rank, thr, d.phys.T, st.a);
for (let s = 0; s < +steps; s++) PV.simStep(st, +tau, s, true, d.phys);
out.p = Array.from(st.p);
process.stdout.write(JSON.stringify(out));

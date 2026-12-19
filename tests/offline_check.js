/* Runs the arithmetic of the app (web/core.js) on what test_offline.py hands it, and prints what it gives.
       node offline_check.js core.js asked.json
   asked.json: {config, images: [{rgba, width, height}], cases: [{id, samples}], chain: {prepared, samples: {...}}} */
const fs = require('fs');
const core = require(process.argv[2]);
const asked = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const config = asked.config;

const safely = f => {
  try {
    return f();
  } catch (problem) {
    return {error: String(problem.message || problem)};
  }
};
const one = config.vectors.chain[0];
const prepared = asked.chain.prepared;
const moved = prepared.slice(1).concat(prepared.slice(0, 1));          // every value one place on: the same sum
const single = prepared.slice();
single[[...prepared.keys()].find(i => !one.at.includes(i))] += 5;                          // one value, at a place that is not looked at singly

console.log(JSON.stringify({
  weights: core.weights(4, 2).map(w => ({lo: w.lo, k: Array.from(w.k)})),
  prepared: asked.images.map(image => Array.from(core.prepare(Uint8ClampedArray.from(image.rgba), image.width, image.height, config.input))),
  results: asked.cases.map(c => safely(() => core.read(config, c.samples, c.id))),
  cards: asked.cases.map(c => safely(() => core.card(core.read(config, c.samples, c.id), config.card, ''))),
  rule: core.checkRule(config),
  ruleWithOtherLimits: core.checkRule(asked.otherLimits),
  preparedRight: core.checkPrepared(prepared, one),
  preparedMoved: core.checkPrepared(moved, one),
  preparedSingle: core.checkPrepared(single, one),
  passes: Object.fromEntries(Object.entries(asked.chain.samples).map(([name, samples]) => [name, core.checkPasses(samples, asked.chain.one)])),
  passesOfOneAnswer: Object.fromEntries(Object.entries(asked.chain.samples).map(([name, samples]) => [name, core.checkPasses(samples, asked.chain.still)])),
}));

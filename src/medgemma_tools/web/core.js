/* The arithmetic of the app: the image as the network takes it, what the passes say, the rule, the result card.
   Every function here has its counterpart in Python (offline.py, uncertainty.py, calibration.py, tool.py, display.py)
   and must give the same numbers and the same card: the export writes examples into config.json, and the app checks
   itself against them before it reads anything. One file, run by the browser and, in the tests, by node. */
(function (core) {
  'use strict';

  // ------------------------------------------------------------------ the image
  /* how much of every input pixel goes into every output pixel along one side: a triangle around the centre of the
     output pixel, as wide as the pixels it covers. [{lo, k}] per output pixel. */
  function weights(nIn, nOut) {
    const scale = nIn / nOut, support = Math.max(scale, 1), out = [];
    for (let i = 0; i < nOut; i++) {
      const centre = scale * (i + 0.5);
      const lo = Math.max(Math.trunc(centre - support + 0.5), 0), hi = Math.min(Math.trunc(centre + support + 0.5), nIn);
      const k = new Float64Array(hi - lo);
      let total = 0;
      for (let j = lo; j < hi; j++) {
        k[j - lo] = Math.max(0, 1 - Math.abs((j - centre + 0.5) / support));
        total += k[j - lo];
      }
      for (let j = 0; j < k.length; j++) k[j] /= total;
      out.push({lo: lo, k: k});
    }
    return out;
  }

  /* rgba: the bytes of a canvas [height, width, 4], already on white; how: config.input.
     -> Float32Array [channels, height, width] of the size the network takes */
  function prepare(rgba, width, height, how) {
    const c = how.colour === 'grey' ? 1 : 3, H = how.size[0], W = how.size[1];
    const across = weights(width, W), down = weights(height, H);
    const rows = new Float64Array(height * W * c);            // along the rows first
    for (let y = 0; y < height; y++) {
      for (let i = 0; i < W; i++) {
        const lo = across[i].lo, k = across[i].k;
        for (let ch = 0; ch < c; ch++) {
          let s = 0;
          for (let j = 0; j < k.length; j++) {
            const at = 4 * (y * width + lo + j);
            const v = c === 3 ? rgba[at + ch] : (rgba[at] * 19595 + rgba[at + 1] * 38470 + rgba[at + 2] * 7471 + 32768) >>> 16;
            s += k[j] * (v / 255);
          }
          rows[(y * W + i) * c + ch] = s;
        }
      }
    }
    const out = new Float32Array(c * H * W);
    for (let i = 0; i < H; i++) {
      const lo = down[i].lo, k = down[i].k;
      for (let x = 0; x < W; x++) {
        for (let ch = 0; ch < c; ch++) {
          let s = 0;
          for (let j = 0; j < k.length; j++) s += k[j] * rows[((lo + j) * W + x) * c + ch];
          out[(ch * H + i) * W + x] = (s - how.mean[ch]) / how.std[ch];
        }
      }
    }
    return out;
  }

  // ------------------------------------------------------------------ what the passes say
  function entropy(p) {
    p = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
    return -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
  }

  function quantile(sorted, q) {                               // between the two nearest passes, as numpy does it
    const at = q * (sorted.length - 1), lo = Math.floor(at), hi = Math.min(lo + 1, sorted.length - 1), t = at - lo;
    const a = sorted[lo], b = sorted[hi];
    return t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t;
  }

  /* values: the probabilities of the passes for one finding -> {p, entropy, low, high, model_uncertainty};
     the last three are null for one pass */
  function summarise(values, level) {
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const out = {p: mean, entropy: entropy(mean), low: null, high: null, model_uncertainty: null};
    if (values.length > 1) {
      const sorted = Float64Array.from(values).sort();
      out.low = quantile(sorted, (1 - level) / 2);
      out.high = quantile(sorted, (1 + level) / 2);
      out.model_uncertainty = Math.max(out.entropy - values.reduce((a, b) => a + entropy(b), 0) / values.length, 0);
    }
    return out;
  }

  function recalibrate(p, ab) {
    if (p === null || !ab) return p;
    const clipped = Math.min(Math.max(p, 1e-7), 1 - 1e-7);
    return 1 / (1 + Math.exp(-(ab[0] * Math.log(clipped / (1 - clipped)) + ab[1])));
  }

  function decide(low, high, limits) {
    let out = 'refer';
    if (limits[0] !== null && high <= limits[0]) out = 'absent';
    if (limits[1] !== null && low >= limits[1]) out = 'present';
    return out;
  }

  const round = (x, digits) => Number(x.toFixed(digits));

  /* samples: [passes][labels] probabilities of one case -> the result of the case, decided by the validated rule alone:
     reported when every finding is inside its limits, referred otherwise */
  function read(config, samples, caseId) {
    const by = config.by, limits = config.limits, findings = [], verdicts = {};
    if (!limits || !limits.validated) throw new Error('This app has no validated limits.');
    if (by === 'interval' && limits.samples !== samples.length) {
      throw new Error('The limits were set with ' + limits.samples + ' passes per case, this case has ' + samples.length + '.');
    }
    for (const row of samples) {
      if (row.length !== config.tool.labels.length || row.some(v => !(v >= 0 && v <= 1))) throw new Error('The network gave no probabilities.');
    }
    config.tool.findings.forEach(function (finding, j) {
      const how = limits.findings[finding];
      const raw = summarise(samples.map(row => row[config.tool.index[j]]), config.level);
      const p = recalibrate(raw.p, how.recalibration), low = recalibrate(raw.low, how.recalibration), high = recalibrate(raw.high, how.recalibration);
      const ends = by === 'interval' ? [low, high] : [p, p];
      verdicts[finding] = decide(ends[0], ends[1], how.limits[by]);
      findings.push({finding: finding, tool: config.tool.name, probability: round(p, 3), interval: low === null ? null : [round(low, 3), round(high, 3)],
                     level: low === null ? null : Math.round(100 * config.level), verdict: verdicts[finding], limits: how.limits[by].slice(), by: by, validated: true});
    });
    const refer = Object.values(verdicts).includes('refer');
    const present = refer ? [] : config.tool.findings.filter(f => verdicts[f] === 'present').sort();
    return {case_id: caseId, action: refer ? 'refer' : 'report', findings_present: present,
            findings_absent: refer ? [] : config.tool.findings.filter(f => !present.includes(f)).sort(),
            why: config.why[refer ? 'refer' : 'report'], validated: true, model: null, findings: findings, verdicts: verdicts};
  }

  // ------------------------------------------------------------------ the result card (display.py)
  const escape = text => String(text).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#x27;');
  const fixed = x => x.toFixed(3);
  const percent = value => (100 * Math.min(1, Math.max(0, value))).toFixed(1) + '%';

  function headline(result) {
    if (result.action !== 'report') return 'Referred to a doctor';
    return result.findings_present.length ? 'Reported: ' + result.findings_present.join(', ') : 'Reported: nothing found';
  }

  function sentence(text) {
    text = String(text).trim();
    return text ? text[0].toUpperCase() + text.slice(1) + (/[.!?]$/.test(text) ? '' : '.') : '';
  }

  function limitsNote(f) {
    if (!f.limits) return 'No limits: nothing checks the model on this finding.';
    const what = f.by === 'interval' ? 'interval' : 'probability';
    const absent = f.limits[0] !== null ? 'absent if the ' + what + ' stays at or below ' + fixed(f.limits[0]) : 'never absent without a doctor';
    const present = f.limits[1] !== null ? 'present at or above ' + fixed(f.limits[1]) : 'never present without a doctor';
    return sentence((f.validated ? 'Validated limits' : 'Limits set by hand, not validated') + ': ' + absent + ', ' + present);
  }

  const measured = f => f.interval ? (f.level || 95) + ' % interval ' + fixed(f.interval[0]) + ' to ' + fixed(f.interval[1]) : 'One pass: no interval';
  const lower = text => text[0].toLowerCase() + text.slice(1);

  function track(f) {
    let parts = '';
    if (f.limits) {
      if (f.limits[0] !== null) parts += '<div class="mgt-zone" style="left: 0; width: ' + percent(f.limits[0]) + '"></div>';
      if (f.limits[1] !== null) parts += '<div class="mgt-zone mgt-right" style="left: ' + percent(f.limits[1]) + '; right: 0"></div>';
    }
    if (f.interval) {
      parts += '<div class="mgt-band" style="left: ' + percent(f.interval[0]) + '; width: ' + percent(Math.max(0, f.interval[1] - f.interval[0])) + '"></div>';
    }
    parts += '<div class="mgt-dot" style="left: ' + percent(f.probability) + '"></div>';
    const said = 'Probability ' + fixed(f.probability) + ', ' + lower(measured(f)) + '. ' + limitsNote(f);
    return '<div class="mgt-track" role="img" aria-label="' + escape(said) + '">' + parts + '</div>';
  }

  /* look: config.card (the style, icons and words of display.py); thumb: the HTML of a small copy of the image, or '' */
  function card(result, look, thumb) {
    const action = result.action === 'report' ? 'report' : 'refer', title = 'Case ' + result.case_id;
    const head = '<div class="mgt-head">' + (thumb || '') + '<div><div class="mgt-case">' + escape(title) + '</div><div class="mgt-status">' + look.icons[action] +
      '<span>' + escape(headline(result)) + '</span></div><div class="mgt-why">' + escape(sentence(result.why)) + '</div></div></div>';
    const findings = result.findings.map(f =>
      '<div class="mgt-finding"><div class="mgt-row"><div class="mgt-name">' + escape(f.finding) + '</div><div class="mgt-verdict">' +
      escape(look.words[f.verdict] || 'No limits') + '</div></div><div class="mgt-row"><div class="mgt-p">' + fixed(f.probability) +
      '</div><div class="mgt-note">' + escape(measured(f)) + '</div></div>' + track(f) + '<div class="mgt-note">' + escape(limitsNote(f)) + '</div></div>').join('');
    return '<style>' + look.style + '</style><div class="mgt-card" role="group" aria-label="' + escape(title + '. ' + headline(result)) + '">' + head + findings +
      '<div class="mgt-foot"><p>Research software. Not a medical device, and not for a diagnosis.</p></div></div>';
  }

  // ------------------------------------------------------------------ the checks of the app against the export
  function same(a, b, tolerance) {                             // two results, numbers up to a tolerance
    if (typeof a === 'number' && typeof b === 'number') return Math.abs(a - b) <= tolerance;
    if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return a === b;
    const keys = Object.keys(a);
    return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length && keys.every(k => k in b && same(a[k], b[k], tolerance));
  }

  /* the rule and the card on the export's examples: '' if this device computes what the export computed, else what differs */
  function checkRule(config) {
    for (const one of config.vectors.rule) {
      const result = read(config, one.samples, one.result.case_id);
      const expected = Object.assign({}, one.result);
      if (!same(result, expected, 1e-9)) return 'the rule gives another result for ' + one.result.case_id;
      if (card(result, config.card, '') !== one.card) return 'the card of ' + one.result.case_id + ' is drawn differently';
    }
    return '';
  }

  /* x: a prepared example (prepare's output); one: its entry in config.vectors.chain */
  function checkPrepared(x, one) {
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i];
    if (Math.abs(sum - one.sum) > 1e-4 * x.length) return 'the image is prepared differently (sum ' + sum.toFixed(3) + ', expected ' + one.sum.toFixed(3) + ')';
    for (let i = 0; i < one.at.length; i++) {
      if (Math.abs(x[one.at[i]] - one.values[i]) > 1e-4) return 'the image is prepared differently (value ' + one.at[i] + ')';
    }
    return '';
  }

  /* samples: [passes][labels] of the example on this device. Its mean must be the export's, as far as that many passes
     can tell. And passes that all agree are a frozen network, unless they could agree by chance: one.mode is the share
     of the most common answer among the export's passes (1 for a network that gives one answer; near 1 where the
     output is so close to 0 or 1 that most passes round to the same number). */
  function checkPasses(samples, one) {
    const n = samples.length;
    for (let j = 0; j < one.mean.length; j++) {
      const mean = samples.reduce((a, row) => a + row[j], 0) / n;
      if (Math.abs(mean - one.mean[j]) > 5 * one.sd[j] * Math.sqrt(1 / n + 1 / one.passes) + 1e-3) {
        return 'the network answers ' + mean.toFixed(4) + ' where the export had ' + one.mean[j].toFixed(4);
      }
    }
    const agree = samples.every(row => row.every((v, j) => v === samples[0][j]));
    if (agree && n > 1 && Math.pow(one.mode, n - 1) < 1e-6) return 'the passes of the network do not differ here';
    if (!agree && one.mode === 1) return 'the passes of the network differ here, and did not at the export';
    return '';
  }

  Object.assign(core, {weights, prepare, entropy, summarise, recalibrate, decide, read, card, headline, same, checkRule, checkPrepared, checkPasses});
})(typeof module !== 'undefined' && module.exports ? module.exports : (self.MGT = {}));

const fit = data.fit,
  cuts = data.cuts;
const by = (id) => document.getElementById(id);
const euros = (x) => new Intl.NumberFormat('en-IE', { style: 'currency', currency: 'EUR' }).format(x);
const num = (x) => x.toLocaleString('en-US', { maximumFractionDigits: 2 });
const signed = (x) => (x > 0 ? '+' : '') + euros(x);
const fields = {
  DrivAge: 'Driver age (years)',
  BonusMalus: 'Bonus–malus score',
  VehAge: 'Vehicle age (years)',
  VehPower: 'Vehicle power class',
  VehBrand: 'Brand code',
  VehGas: 'Fuel type',
  Area: 'Area code',
  Region: 'Region code',
  Density: 'People per km²',
  Exposure: 'Coverage (years)',
};
const lead = 'Poisson x Gamma';
const pretty = (s) => s.replace(' x ', ' × ').replace('CV ', 'Tuned ');
function tableRow(id, values) {
  const tr = by(id).insertRow();
  for (const value of values) tr.insertCell().textContent = value;
}
function item(id, label, value) {
  const row = document.createElement('div'),
    name = document.createElement('span'),
    amount = document.createElement('b');
  row.className = 'row';
  name.textContent = label;
  amount.textContent = value;
  row.append(name, amount);
  by(id).append(row);
}
function band(x, edges) {
  const i = edges.findIndex((v) => x <= v);
  const lower = i === 0 ? '-inf' : edges[i < 0 ? edges.length - 1 : i - 1].toFixed(1);
  return '(' + lower + ', ' + (i < 0 ? 'inf' : edges[i].toFixed(1)) + ']';
}
function predict(p) {
  const z = fit.names.map((name) => {
    if (name === 'num__Density') return (Math.log1p(p.Density) - fit.mean) / fit.sd;
    const [key, level] = name.slice(5).split('_');
    return Number((cuts[key] ? band(p[key], cuts[key]) : p[key]) === level);
  });
  const glm = (m) => Math.exp(m.weights.reduce((s, v, i) => s + v * z[i], m.intercept));
  const frequency = glm(fit.frequency),
    severity = glm(fit.severity);
  // XGBoost received CSR input: omitted one-hot zeros follow the learned missing branch.
  function boosted(model) {
    let margin = Math.fround(Math.log(model.base));
    for (const tree of model.trees) {
      let i = 0;
      while (tree[i][0] >= 0) {
        const [left, right, defaultLeft, index, threshold] = tree[i],
          v = Math.fround(z[index]);
        i = v === 0 ? (defaultLeft ? left : right) : v < Math.fround(threshold) ? left : right;
      }
      margin = Math.fround(margin + Math.fround(tree[i][4]));
    }
    return Math.exp(margin) * severity;
  }
  return {
    frequency,
    severity,
    prices: [
      frequency * severity * fit.scales['Poisson x Gamma'],
      glm(fit.direct) * fit.scales['Direct Tweedie'],
      boosted(fit) * fit.scales['XGBoost x Gamma'],
      boosted(fit.tuned) * fit.scales['CV XGBoost x Gamma'],
    ],
  };
}

const labels = [pretty(lead), 'Direct Tweedie', 'XGBoost × Gamma', 'Tuned XGBoost × Gamma'];
for (const [key, name] of Object.entries(fields)) {
  const values = data.fields[key],
    category = typeof values[0] === 'string';
  const input = document.createElement(category ? 'select' : 'input');
  input.id = key;
  input.required = true;
  if (category) {
    for (const v of values) input.add(new Option(v, v));
  } else {
    input.type = 'number';
    input.min = values[0];
    input.max = values[1];
    input.step = key === 'Exposure' ? 'any' : 1;
    input.title = values.join(' – ');
  }
  const label = document.createElement('label');
  label.textContent = name;
  label.append(input);
  by(['Area', 'Region', 'Density', 'Exposure'].includes(key) ? 'place' : 'driver').append(label);
}
data.cases.forEach((c, i) =>
  by('preset').add(
    new Option(['Young driver', 'Mid-career driver', 'Senior driver'][i] + ' · Policy ' + c.IDpol, i),
  ),
);
let scenario = null;
function baseProfile() {
  return by('preset').value === 'personal' ? scenario : data.cases[Number(by('preset').value)];
}
function inputs() {
  return Object.fromEntries(
    Object.keys(fields).map((k) => [k, by(k).type === 'number' ? Number(by(k).value) : by(k).value]),
  );
}
function compare(c, p, r, changed) {
  by('compare').hidden = !changed.length;
  by('factors').replaceChildren();
  if (!changed.length) return;
  const start = predict(c);
  const base = start.prices[0],
    annual = r.prices[0];
  by('difference').textContent =
    'Starting amount ' +
    euros(base) +
    '/year · ' +
    signed(annual - base) +
    ' per year · ' +
    signed(annual * p.Exposure - base * c.Exposure) +
    ' over the term.';
  for (const key of changed) {
    const single = predict({ ...c, [key]: p[key] });
    const ratio = (x) => '×' + x.toFixed(3);
    const name = fields[key] + ' ' + c[key] + ' → ' + p[key];
    tableRow('factors', [
      name,
      ratio(single.frequency / start.frequency),
      ratio(single.severity / start.severity),
      ratio(single.prices[0] / base),
    ]);
  }
  if (changed.includes('Exposure')) by('difference').textContent += ' Coverage scales term loss only.';
}
function riskGroup(annual) {
  const edges = data.edges;
  if (annual < edges[0] || annual > edges.at(-1)) return -1;
  return edges.slice(1).findIndex((edge) => annual <= edge);
}
let selected = -1;
function render() {
  const p = inputs(),
    r = predict(p),
    c = baseProfile();
  const changes = Object.keys(fields).filter((k) => p[k] !== c[k]);
  const annual = r.prices[0],
    expected = r.frequency * p.Exposure;
  by('annual').textContent = euros(annual);
  by('freq').textContent = r.frequency.toFixed(4);
  by('sev').textContent = euros(r.severity);
  by('term').textContent =
    euros(annual * p.Exposure) +
    ' expected over ' +
    p.Exposure +
    (p.Exposure === 1 ? ' year' : ' years');
  by('chance').textContent =
    (-100 * Math.expm1(-expected)).toFixed(2) +
    '% chance of at least one payout during the term under the Poisson model.';
  by('formula').textContent =
    'Annual payout frequency × mean payout × ' +
    fit.scales[lead].toFixed(4) +
    ' training calibration factor. The expected number of payout rows over this term is ' +
    expected.toFixed(4) +
    '.';
  by('models').replaceChildren();
  labels.forEach((label, i) => item('models', label, euros(r.prices[i])));
  compare(c, p, r, changes);
  const groups = data.bands.filter((row) => row.model === lead);
  selected = riskGroup(annual);
  const group = groups[selected],
    evidence = data.evidence[selected];
  by('context').textContent = group
    ? 'Group ' +
      (selected + 1) +
      ' of ' +
      groups.length +
      ' · ' +
      num(group.policies) +
      ' test policies with similar scores. Predicted ' +
      euros(group.predicted_rate) +
      ' vs ' +
      euros(group.observed_rate) +
      ' observed per policy-year.'
    : 'This score falls outside the held-out range. No test group is comparable.';
  by('precision').textContent = group
    ? ((100 * evidence.zero) / group.policies).toFixed(1) +
      '% had no matched payment during their recorded terms. The 95% bootstrap interval for the group’s observed annual average is ' +
      euros(evidence.low) +
      ' to ' +
      euros(evidence.high) +
      '. Individual losses can lie far outside it.'
    : '';
  by('output').hidden = false;
  by('observed').hidden = true;
  by('observed').textContent = '';
  by('reveal').hidden = changes.length > 0 || !c.IDpol;
  by('history').textContent = !c.IDpol
    ? 'Estimator profile. This scenario has no recorded outcome.'
    : changes.length
      ? 'Edited scenario. No recorded outcome is available.'
      : 'Policy ' +
        c.IDpol +
        ' was held out of training. Compare its recorded term loss with the expected amount.';
  by('status').textContent = !c.IDpol
    ? 'Showing a hypothetical profile.'
    : changes.length
      ? 'Showing changes from the original case.'
      : 'Showing original policy.';
}
function loadCase() {
  const c = baseProfile();
  for (const key in fields) by(key).value = c[key];
  render();
}
function endDemo() {
  by('guide').hidden = true;
  by('prompt').textContent = '';
}
by('preset').onchange = by('reset').onclick = () => {
  endDemo();
  loadCase();
};
by('policy').oninput = () => {
  endDemo();
  selected = -1;
  by('output').hidden = by('reveal').hidden = by('observed').hidden = true;
  by('observed').textContent = '';
  by('history').textContent = 'Outcomes are available only for original cases.';
  by('status').textContent = 'Inputs changed. Calculate to update the estimate.';
};
by('policy').onsubmit = (e) => {
  e.preventDefault();
  endDemo();
  render();
};
by('reveal').onclick = () => {
  const c = baseProfile();
  const p = inputs();
  if (!c.IDpol || !Object.keys(fields).every((k) => p[k] === c[k])) return;
  by('observed').textContent =
    c.Paid +
    ' matched payout ' +
    (c.Paid === 1 ? 'row' : 'rows') +
    ' · ' +
    euros(c.Loss) +
    ' recorded for this term. One outcome can differ sharply from the expected loss.';
  by('observed').hidden = false;
  by('reveal').hidden = true;
};

const steps = [
  ['How close should one payment be to the expected loss?', 'Reveal outcome'],
  ['What happens if the bonus–malus score rises from 62 to 100?', 'Set score to 100'],
  ['Which moves more, frequency or severity? Now try six months of coverage.', 'Halve coverage'],
  [
    'Why did term loss fall while annual loss stayed the same? Check how the group performed.',
    'Check group results',
  ],
];
let step = 0;
function showStep() {
  by('prompt').textContent = step + 1 + ' / ' + steps.length + ' · ' + steps[step][0];
  by('next').textContent = steps[step][1];
}
by('demo').onclick = () => {
  tab('sim');
  by('preset').value = '1';
  loadCase();
  step = 0;
  showStep();
  by('guide').hidden = false;
};
by('finish').onclick = () => {
  endDemo();
  loadCase();
};
by('next').onclick = () => {
  if (step === 0) {
    by('reveal').click();
  } else if (step === 1) {
    by('BonusMalus').value = 100;
    render();
  } else if (step === 2) {
    by('Exposure').value = 0.5;
    render();
  } else {
    endDemo();
    by('toBands').click();
    return;
  }
  step++;
  showStep();
  if (step === 1) by('prompt').prepend(by('observed').textContent + ' ');
  if (step === 2) by('prompt').prepend(by('difference').textContent + ' ');
  by('guide').scrollIntoView({ block: 'nearest' });
};

const h = data.summary,
  actual = h.test_loss / h.test_exposure;
by('testinfo').textContent =
  num(h.test) +
  ' test policies · ' +
  num(h.train) +
  ' training policies · ' +
  euros(actual) +
  ' observed per test policy-year.';
for (const row of data.results) {
  tableRow('rows', [
    pretty(row.model),
    row.tweedie_deviance.toFixed(3),
    row.gini.toFixed(3),
    row.predicted_over_observed.toFixed(3),
    euros(row.annual_eur),
  ]);
  by('bandModel').add(new Option(pretty(row.model), row.model));
}
const mainModel = data.results.find((r) => r.model === lead);
const error = (mainModel.predicted_over_observed - 1) * 100;
by('interpret').textContent =
  'The two-part model estimated ' +
  euros(mainModel.annual_eur) +
  ' per policy-year. Its total was ' +
  Math.abs(error).toFixed(2) +
  '% ' +
  (error >= 0 ? 'above' : 'below') +
  ' the observed total.';
for (const r of data.intervals)
  tableRow('intervals', [
    pretty(r.model),
    r.delta.toFixed(3),
    r.low95.toFixed(3) + ' to ' + r.high95.toFixed(3),
  ]);
by('uncertainty').textContent = data.intervals.every((r) => r.low95 <= 0 && r.high95 >= 0)
  ? 'All three intervals include zero. The tuned model has the lowest point deviance, but its advantage over Poisson × Gamma is uncertain.'
  : 'An interval crossing zero leaves the direction of the difference uncertain.';
function drawGroups() {
  const model = by('bandModel').value;
  const rows = data.bands.filter((row) => row.model === model);
  const max = Math.max(...rows.flatMap((r) => [r.predicted_rate, r.observed_rate]));
  by('plot').replaceChildren();
  by('groups').replaceChildren();
  let worst = 0;
  const difference = (r) => r.predicted_rate - r.observed_rate;
  rows.forEach((row, i) => {
    if (Math.abs(difference(row)) > Math.abs(difference(rows[worst]))) worst = i;
    const name = rows.length === 1 ? 'All' : String(i + 1);
    const highlight = model === lead && i === selected;
    const group = document.createElement('div'),
      pair = document.createElement('div');
    group.className = 'group' + (highlight ? ' active' : '');
    pair.className = 'pair';
    group.title = 'Predicted ' + euros(row.predicted_rate) + ' · Observed ' + euros(row.observed_rate);
    for (const [key, cls] of [
      ['predicted_rate', 'bar'],
      ['observed_rate', 'bar actual'],
    ]) {
      const bar = document.createElement('div');
      bar.className = cls;
      bar.style.height = (100 * row[key]) / max + '%';
      pair.append(bar);
    }
    group.append(pair, name);
    by('plot').append(group);
    tableRow('groups', [
      name + (highlight ? ' · current score' : ''),
      num(row.policies),
      num(row.years),
      euros(row.predicted_rate),
      euros(row.observed_rate),
      signed(difference(row)),
    ]);
    if (highlight) by('groups').lastElementChild.className = 'active';
  });
  by('gap').textContent =
    (rows.length === 1 ? 'Entire portfolio' : 'Largest absolute gap in group ' + (worst + 1)) +
    ' · ' +
    signed(difference(rows[worst])) +
    ' per policy-year (predicted minus observed).';
  const info = data.evidence[selected];
  by('sampling').hidden = model !== lead || !info;
  by('sampling').textContent =
    model === lead && info
      ? 'Current score · Group ' +
        (selected + 1) +
        ': ' +
        euros(rows[selected].predicted_rate) +
        ' predicted and ' +
        euros(rows[selected].observed_rate) +
        ' observed per year. Resampling policies within this fixed group 400 times gives a 95% percentile interval of ' +
        euros(info.low) +
        ' to ' +
        euros(info.high) +
        ' for the observed group mean. It excludes training uncertainty and cannot predict one driver’s payout.'
      : '';
}
by('bandModel').value = lead;
by('bandModel').onchange = drawGroups;
for (const r of data.cv) {
  tableRow('cv', [
    r.depth,
    r.trees,
    r.train_poisson.toFixed(5),
    r.validation_poisson.toFixed(5),
    r.poisson_gap.toFixed(5),
  ]);
}
by('cv').firstElementChild.className = 'active';
by('selection').textContent =
  'Selected by mean validation error · depth ' +
  data.cv[0].depth +
  ' with ' +
  data.cv[0].trees +
  ' trees. The final refit uses all ' +
  num(h.train) +
  ' training policies.';
const a = data.audit;
by('audit').textContent =
  num(a.policies) +
  ' policies and ' +
  num(a.payouts) +
  ' payment rows are linked by policy ID. Payments are summed before joining, so every policy appears once.';
item('totals', 'Reported claims', num(a.reported_claims));
item('totals', 'Matched payouts', num(a.paid_claims) + ' · ' + euros(a.matched_loss));
item('totals', 'Unmatched rows excluded', num(a.unmatched_rows) + ' · ' + euros(a.unmatched_euros));
item('totals', 'Policies where counts differ', num(a.count_disagreements));
item('totals', 'Policies with no matched payment', (100 * a.zero_paid_share).toFixed(2) + '%');
item('totals', 'Terms above one year retained', num(a.long_exposure));
by('tail').textContent =
  'The largest 1% of matched payments account for ' +
  (100 * a.top_one_percent_loss).toFixed(1) +
  '% of paid euros. The largest payment was ' +
  euros(a.max_payout) +
  '. No cap was applied.';
for (const r of data.counts)
  tableRow('counts', [r.family, r.annual_rate.toFixed(4), r.alpha.toFixed(4), num(r.AIC)]);
const nb = data.counts.find((r) => r.family === 'Negative binomial');
by('countTest').textContent =
  'Likelihood ratio ' +
  num(nb.LR) +
  ' · boundary-adjusted p ' +
  (nb.boundary_p < 0.001 ? '< 0.001' : '= ' + nb.boundary_p.toFixed(3)) +
  '. ' +
  (nb.boundary_p < 0.05
    ? 'The negative binomial captures extra variation in reported counts.'
    : 'The data do not establish extra dispersion at 5%.');
for (const r of data.severities)
  tableRow('amounts', [r.family, num(r.AIC), r.KS.toFixed(4), r.bootstrap_p.toFixed(3)]);
const best = data.severities.reduce((x, y) => (x.AIC < y.AIC ? x : y));
by('amountTest').textContent =
  best.family +
  ' has the lowest AIC. ' +
  data.severities.filter((r) => r.bootstrap_p < 0.05).length +
  ' of ' +
  data.severities.length +
  ' families fail the 5% test with 199 refitted simulations each.';
const views = { sim: 'simview', valid: 'validation', study: 'evidence' };
function tab(key) {
  for (const [id, view] of Object.entries(views)) {
    by(view).hidden = key !== id;
    by(id).setAttribute('aria-pressed', key === id);
  }
  if (key === 'valid') drawGroups();
  window.scrollTo(0, 0);
}
for (const key in views) by(key).onclick = () => tab(key);
by('toBands').onclick = () => {
  by('bandModel').value = lead;
  tab('valid');
  by('riskGroups').scrollIntoView();
};
by('toScores').onclick = () => tab('valid');
loadCase();
// Driver scenarios use the same fitted model as the detailed lab.
const symbols = {
  dial: 'M3 18a10 10 0 1 1 18 0H3ZM12 14l5-6M6 13h1m5-6v1',
  compare: 'M3 6h17l-4-4M21 18H4l4 4M4 6v6m16 6v-6',
  chart: 'M4 3v17h17M8 15v-4m5 4V5m5 10V8',
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3q-1 .3-1 2m0 3h.01',
  play: 'M6 4l13 8-13 8V4Z',
  reset: 'M3 11a9 9 0 1 1 2 7M3 4v7h7',
  shield: 'M12 2 3 6v5q0 7 9 11 9-4 9-11V6ZM8 12l3 3 5-6',
  balance: 'M2 12h20M12 2v20M5 7l7-3 7 3M5 7l-3 8q3 4 6 0L5 7m14 0-3 8q3 4 6 0l-3-8M7 22h10',
  rise: 'M2 18l7-7 4 4 9-10m-7 0h7v7',
  pin: 'M20 10q0 5-8 12Q4 15 4 10a8 8 0 1 1 16 0ZM15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  back: 'M20 12H4l7 7M4 12l7-7',
  forward: 'M4 12h16l-7 7m7-7-7-7',
  lock: 'M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3m-4 5v2',
  calendar: 'M3 5h18v16H3ZM3 10h18M7 3v4m10-4v4',
  list: 'M4 5h1m4 0h11M4 12h1m4 0h11M4 19h1m4 0h11',
  bookmark: 'M6 3h12v18l-6-4-6 4Z',
  down: 'M6 9l6 6 6-6',
  info: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6m0-10h.01',
  close: 'M5 5l14 14M19 5 5 19',
  plus: 'M4 12h16M12 4v16',
  print: 'M6 9V3h12v6M6 17H3V9h18v8h-3M6 14h12v7H6z',
};
function decorate(scope) {
  for (const icon of scope.querySelectorAll('i[data-icon]')) {
    icon.setAttribute('aria-hidden', 'true');
    icon.innerHTML = '<svg viewBox="0 0 24 24"><path d="' + symbols[icon.dataset.icon] + '"/></svg>';
  }
}
decorate(document);
const regionNames = {
  R11: 'Île-de-France',
  R21: 'Champagne-Ardenne',
  R22: 'Picardie',
  R23: 'Haute-Normandie',
  R24: 'Centre',
  R25: 'Basse-Normandie',
  R26: 'Bourgogne',
  R31: 'Nord-Pas-de-Calais (R31)',
  R41: 'R41 · ambiguous source label',
  R42: 'Alsace',
  R43: 'Franche-Comté',
  R52: 'Pays de la Loire',
  R53: 'Bretagne',
  R54: 'Poitou-Charentes',
  R72: 'Aquitaine',
  R73: 'Midi-Pyrénées',
  R74: 'Limousin',
  R82: 'Rhône-Alpes',
  R83: 'Auvergne',
  R91: 'Languedoc-Roussillon',
  R93: 'Provence-Alpes-Côte d’Azur',
  R94: 'Corse',
};
const areaNames = {
  A: 'Rural countryside',
  B: 'Small village',
  C: 'Small town',
  D: 'Large town or suburb',
  E: 'City',
  F: 'Very dense urban centre',
};
const pages = ['driverPage', 'vehiclePage', 'locationPage'];
const initial = {
  age: 35,
  rating: 100,
  months: 12,
  carAge: 5,
  fuel: 'Regular',
  power: 6,
  region: 'R82',
  areaType: 'D',
};
let personal = { ...initial },
  stage = 0,
  exact = false,
  saved = [],
  nextName = 1;
const selectAll = (selector) => Array.from(document.querySelectorAll(selector));
const integerFields = ['age', 'rating', 'carAge'];
const powerName = (v) =>
  v <= 5 ? 'Lower' : v <= 7 ? 'Mid-range' : v <= 9 ? 'Upper mid-range' : v <= 12 ? 'High' : 'Very high';
for (const code of [...data.fields.Region].sort((a, b) => regionNames[a].localeCompare(regionNames[b])))
  by('region').add(new Option(regionNames[code], code));
for (let i = data.fields.VehPower[0]; i <= data.fields.VehPower[1]; i++)
  by('power').add(new Option(powerName(i) + ' · class ' + i, i));
function setAreas() {
  const available = data.shortcuts.densities[personal.region];
  by('areaType').replaceChildren();
  for (const key of Object.keys(available)) by('areaType').add(new Option(areaNames[key], key));
  if (!Object.hasOwn(available, personal.areaType)) personal.areaType = 'C';
  by('areaType').value = personal.areaType;
}
function asPolicy(s) {
  return {
    DrivAge: s.age,
    BonusMalus: s.rating,
    VehAge: s.carAge,
    VehPower: s.power,
    VehGas: s.fuel,
    VehBrand: data.shortcuts.brand,
    Region: s.region,
    Area: s.areaType,
    Density: data.shortcuts.densities[s.region][s.areaType],
    Exposure: s.months / 12,
  };
}
function estimate(s) {
  const p = asPolicy(s),
    result = predict(p);
  return {
    ...result,
    p,
    annual: result.prices[0],
    term: result.prices[0] * p.Exposure,
    probability: -Math.expm1(-result.frequency * p.Exposure),
    group: riskGroup(result.prices[0]),
  };
}
function pct(value) {
  return (value * 100).toFixed(2) + '%';
}
function profileRows(s) {
  const p = asPolicy(s);
  return [
    ['Driver age', s.age + ' years'],
    ['Insurance score', s.rating],
    ['Coverage', s.months + ' months'],
    ['Vehicle age', s.carAge + ' years'],
    ['Power class', s.power + ' · ' + powerName(s.power)],
    ['Fuel', s.fuel === 'Regular' ? 'Petrol' : 'Diesel'],
    ['Brand group', p.VehBrand + ' · assumed'],
    ['French region', regionNames[s.region]],
    ['Local area', areaNames[s.areaType]],
    ['Density used', num(p.Density) + ' people/km²'],
  ];
}
function fillRows(id, rows) {
  by(id).replaceChildren();
  for (const [name, value] of rows) item(id, name, value);
}
const assumptions =
  'The brand groups are anonymous, so the estimator uses ' +
  data.shortcuts.brand +
  ', the most common training group. Area choices use a typical population density from training policies in the selected region. The example values are editable scenarios.';
function displayStep(index, focus = false) {
  stage = index;
  pages.forEach((page, i) => (by(page).hidden = i !== index));
  selectAll('[data-step]').forEach((btn, i) => {
    if (i === index) btn.setAttribute('aria-current', 'step');
    else btn.removeAttribute('aria-current');
    btn.classList.toggle('done', i < index);
    btn.querySelector('b').textContent = i < index ? '✓' : i + 1;
  });
  by('backStep').hidden = index === 0;
  by('privacy').hidden = index !== 0;
  by('nextStep').querySelector('span').textContent = [
    'Continue to vehicle',
    'Continue to location',
    'Review estimate',
  ][index];
  if (focus) {
    const heading = by(pages[index]).querySelector('h2');
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    if (innerWidth <= 960) document.querySelector('.journey').scrollIntoView({ block: 'start' });
  }
}
function updateLimits() {
  for (const id of ['age', 'carAge']) {
    const range = by(id + 'Range');
    range.value = personal[id];
    range.style.setProperty(
      '--progress',
      (100 * (range.valueAsNumber - Number(range.min))) / (range.max - range.min) + '%',
    );
  }
}
function invalidField() {
  return integerFields.find((k) => !by(k).validity.valid);
}
function refreshEstimate() {
  const bad = invalidField();
  const notice = by('problem');
  notice.hidden = !bad;
  if (bad) {
    const name = { age: 'driver age', carAge: 'vehicle age', rating: 'insurance score' }[bad];
    notice.textContent =
      'Enter a whole number for ' + name + ' from ' + by(bad).min + ' to ' + by(bad).max + '.';
  }
  for (const btn of ['saveBtn', 'detailsBtn', 'defaults', 'addFirst']) by(btn).disabled = !!bad;
  by('saveStatus').replaceChildren();
  by('accuracy').replaceChildren();
  by('assumptions').replaceChildren();
  by('duration').textContent = '';
  if (bad) {
    for (const id of ['cost', 'monthValue', 'probability', 'mini']) by(id).textContent = '—';
    by('accuracy').textContent = 'Correct the highlighted input to see a new estimate.';
    return;
  }
  updateLimits();
  const e = estimate(personal);
  by('cost').textContent = euros(e.term);
  by('duration').textContent = ' / ' + personal.months + ' months';
  by('monthValue').textContent = euros(e.annual / 12);
  by('mini').textContent = euros(e.term) + ' / ' + personal.months + ' months';
  by('probability').textContent = pct(e.probability);
  by('localDensity').textContent =
    'Using ' + num(e.p.Density) + ' people per km², typical for this area in the training data.';
  const band = data.bands.filter((row) => row.model === lead)[e.group];
  by('accuracy').innerHTML = '<i data-icon="info"></i><span></span>';
  by('accuracy').querySelector('span').textContent = band
    ? 'For ' +
      num(band.policies) +
      ' test policies with similar scores, the model estimated ' +
      euros(band.predicted_rate) +
      ' per year. The recorded average was ' +
      euros(band.observed_rate) +
      '.'
    : 'This result is outside the range of test scores. There is no comparable group for this profile.';
  decorate(by('accuracy'));
  fillRows('assumptions', profileRows(personal));
  const desc = document.createElement('small');
  desc.textContent = assumptions;
  by('assumptions').append(desc);
  const inspect = document.createElement('button');
  inspect.className = 'bare action';
  inspect.textContent = 'Inspect this profile in the model lab →';
  inspect.onclick = () => {
    endDemo();
    mode('labTab');
    tab('sim');
    scenario = asPolicy(personal);
    if (!by('preset').querySelector('[value="personal"]'))
      by('preset').add(new Option('Estimator profile · hypothetical', 'personal'));
    by('preset').value = 'personal';
    loadCase();
  };
  by('assumptions').append(inspect);
}
function selectButtons() {
  for (const btn of selectAll('button[data-key]')) {
    const { key, value } = btn.dataset;
    btn.setAttribute('aria-pressed', String(personal[key]) === value);
  }
  by('historyChoices').hidden = exact;
  by('manualScore').hidden = !exact;
  by('customScore').textContent = exact ? 'Use sample scores' : 'Use exact score';
}
function loadPersonal(profile) {
  personal = { ...profile };
  exact = ![70, 100, 120].includes(personal.rating);
  for (const key of [...integerFields, 'region', 'fuel', 'power'])
    if (by(key)) by(key).value = profile[key];
  setAreas();
  selectButtons();
  displayStep(0);
  refreshEstimate();
}
for (const id of integerFields) {
  by(id).oninput = () => {
    if (by(id).validity.valid) personal[id] = by(id).valueAsNumber;
    refreshEstimate();
  };
}
for (const id of ['age', 'carAge']) {
  by(id + 'Range').oninput = () => {
    by(id).value = by(id + 'Range').value;
    by(id).oninput();
  };
}
for (const button of selectAll('[data-nudge]'))
  button.onclick = () => {
    const id = button.dataset.nudge,
      field = by(id);
    field.value = Math.min(
      +field.max,
      Math.max(+field.min, personal[id] + Number(button.dataset.delta)),
    );
    field.oninput();
  };
for (const button of selectAll('[data-key]'))
  button.onclick = () => {
    const { key, value } = button.dataset;
    personal[key] = key === 'fuel' ? value : Number(value);
    if (key === 'rating') by('rating').value = value;
    selectButtons();
    refreshEstimate();
  };
by('customScore').onclick = () => {
  exact = !exact;
  if (!exact && ![70, 100, 120].includes(personal.rating)) personal.rating = 100;
  by('rating').value = personal.rating;
  selectButtons();
  refreshEstimate();
  if (exact) by('rating').focus();
};
for (const id of ['power', 'region', 'areaType'])
  by(id).onchange = () => {
    personal[id] = id === 'power' ? +by(id).value : by(id).value;
    if (id === 'region') setAreas();
    refreshEstimate();
  };
function requireValid() {
  const bad = invalidField();
  if (!bad) return true;
  by(bad).focus();
  return false;
}
for (const btn of selectAll('[data-step]'))
  btn.onclick = () => {
    if (requireValid()) displayStep(+btn.dataset.step, true);
  };
by('backStep').onclick = () => {
  if (requireValid()) displayStep(stage - 1, true);
};
by('nextStep').onclick = () => {
  if (!requireValid()) return;
  if (stage === 2) showBreakdown();
  else displayStep(stage + 1, true);
};
by('startOver').onclick = () => {
  loadPersonal(initial);
  by('assumptions').hidden = true;
  by('defaults').setAttribute('aria-expanded', 'false');
};
by('defaults').onclick = () => {
  by('assumptions').hidden = !by('assumptions').hidden;
  by('defaults').setAttribute('aria-expanded', !by('assumptions').hidden);
};
function mode(key) {
  for (const [button, container] of Object.entries({
    estTab: 'estimator',
    compareTab: 'saved',
    labTab: 'lab',
  })) {
    by(button).setAttribute('aria-pressed', key === button);
    by(container).hidden = key !== button;
  }
  if (key === 'compareTab') drawSaved();
  window.scrollTo(0, 0);
}
for (const id of ['estTab', 'compareTab', 'labTab']) by(id).onclick = () => mode(id);
by('mobileTotal').onclick = () => by('preview').scrollIntoView({ block: 'start' });
by('home').onclick = by('editMore').onclick = () => mode('estTab');
by('guidedDemo').onclick = () => {
  mode('labTab');
  by('demo').click();
};
function openDialog(title, content, actions = false) {
  by('popupTitle').textContent = title;
  by('popupBody').innerHTML = content;
  by('popActions').hidden = !actions;
  by('popup').showModal();
  by('popup').scrollTop = 0;
}
by('closePop').onclick = () => by('popup').close();
by('popup').onclick = (e) => {
  const box = by('popup').getBoundingClientRect();
  if (
    e.target === by('popup') &&
    (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)
  )
    by('popup').close();
};
by('printResult').onclick = () => window.print();
const chanceHelp =
  'The two-part model estimates the chance of at least one matched payment during the selected term. It uses the Poisson assumption, 1 − exp(−annual frequency × years). The probability has no separate calibration. It cannot tell you whether you will have an accident.';
by('explainChance').onclick = () => openDialog('Chance of a payout', '<p>' + chanceHelp + '</p>');
by('help').onclick = () =>
  openDialog(
    'How DriveLens works',
    '<h3>1. Set up an example</h3><p>All fields start with example values. Pick a driver age, insurance rating and coverage period. Then choose a car and a French location. Each change updates the estimate.</p>' +
      '<h3>2. Read the result</h3><p>The estimate is an average cost to the insurer across similar policies. A single policy can have zero payments or a much larger loss. The model excludes expenses, tax and profit.</p>' +
      '<h3>3. Compare a change</h3><p>Save a profile, edit one input and save again. Compare up to three estimates until you reload. No personal details are sent anywhere.</p>' +
      '<h3>What is assumed?</h3><p>' +
      assumptions +
      '</p><p>The historical French data has no electric or hybrid category. Use the model lab for exact inputs, validation and the guided demo.</p>',
  );
function showBreakdown() {
  if (!requireValid()) return;
  const e = estimate(personal);
  openDialog(
    'Your estimate',
    '<div class="savedValue">' +
      euros(e.term) +
      ' over ' +
      personal.months +
      ' months</div>' +
      '<p>Average expected claim payments for this scenario, based on historical French motor liability data. This educational estimate cannot be used as an insurance quote.</p>' +
      '<h3>How we got this amount</h3><div id="mathRows"></div>' +
      '<p>Multiply the annual frequency by the mean payment and the calibration factor. Multiply that result by the covered fraction of a year. Figures are rounded for display.</p>' +
      '<h3>Profile and assumptions</h3><div id="summaryInputs"></div><p>' +
      assumptions +
      '</p>' +
      '<h3>How reliable is it?</h3><p id="riskNote"></p><p>' +
      chanceHelp +
      '</p>',
    true,
  );
  fillRows('mathRows', [
    ['Payments per year', e.frequency.toFixed(4)],
    ['Mean cost per payment', euros(e.severity)],
    ['Training adjustment', '× ' + fit.scales[lead].toFixed(4)],
    ['Annual cost', euros(e.annual)],
    ['Chance over this term', pct(e.probability)],
  ]);
  fillRows('summaryInputs', profileRows(personal));
  by('riskNote').textContent =
    by('accuracy').textContent + ' Individual payments can differ sharply from averages.';
}
by('detailsBtn').onclick = showBreakdown;
function drawSaved() {
  by('empty').hidden = saved.length > 0;
  by('savedList').replaceChildren();
  by('countSaved').textContent = saved.length;
  by('countSaved').hidden = !saved.length;
  const notice = by('compareStatus');
  notice.textContent = invalidField()
    ? 'Complete the invalid entry in the estimator before saving another profile.'
    : saved.length === 3
      ? 'Three profiles saved. Remove one to add another. Highlighted inputs differ from the first profile.'
      : saved.length === 1
        ? 'Edit a copy, change one detail and save again to compare the results.'
        : saved.length > 1
          ? 'Highlighted inputs differ from the first profile. Compare annual cost to account for different coverage periods.'
          : '';
  notice.hidden = !notice.textContent;
  by('compareNote').textContent = saved.length
    ? 'Term amounts depend on coverage. Historical French estimates only.'
    : '';
  if (!saved.length) return;
  const first = estimate(saved[0].profile);
  const reference = profileRows(saved[0].profile);
  for (const entry of saved) {
    const e = estimate(entry.profile);
    const card = document.createElement('div');
    card.className = 'panel';
    card.innerHTML =
      '<h2>Profile ' +
      entry.id +
      '</h2><div class="savedValue">' +
      euros(e.term) +
      '</div><div class="sub">For ' +
      entry.profile.months +
      ' months</div>' +
      '<div class="callout">' +
      (entry === saved[0]
        ? 'Reference profile'
        : signed(e.annual - first.annual) + ' per year vs profile ' + saved[0].id) +
      '</div>' +
      '<div id="values' +
      entry.id +
      '"></div><div class="rowButtons"><button>Edit a copy</button><button>Remove</button></div>';
    by('savedList').append(card);
    const target = 'values' + entry.id;
    fillRows(target, [
      ['Annual cost', euros(e.annual)],
      ['Payout chance', pct(e.probability)],
    ]);
    profileRows(entry.profile).forEach(([name, value], i) => {
      const changed = value !== reference[i][1];
      item(target, changed ? 'Δ ' + name : name, value);
      if (changed) by(target).lastElementChild.classList.add('changed');
    });
    const [edit, remove] = card.querySelectorAll('button');
    edit.onclick = () => {
      loadPersonal(entry.profile);
      mode('estTab');
    };
    remove.onclick = () => {
      saved = saved.filter((s) => s !== entry);
      drawSaved();
      by('saveStatus').textContent = '';
    };
  }
}
function save() {
  if (!requireValid()) return;
  const duplicate = saved.some((s) =>
    Object.keys(initial).every((key) => s.profile[key] === personal[key]),
  );
  const full = saved.length >= 3;
  const message = duplicate
    ? 'This profile is already saved.'
    : full
      ? 'Three profiles saved. Remove one to add another.'
      : 'Profile ' + nextName + ' saved in this session.';
  if (!duplicate && !full) saved.push({ id: nextName++, profile: { ...personal } });
  drawSaved();
  by('saveStatus').textContent = message;
  const link = document.createElement('button');
  link.className = 'bare';
  link.textContent = 'Compare →';
  link.onclick = () => mode('compareTab');
  by('saveStatus').append(link);
  return message;
}
by('saveBtn').onclick = by('addFirst').onclick = save;
by('popSave').onclick = () => {
  by('popup').close();
  const message = save();
  mode('compareTab');
  const notice = by('compareStatus');
  if (message && !notice.textContent.startsWith(message))
    notice.textContent = message + ' ' + notice.textContent;
};
loadPersonal(initial);

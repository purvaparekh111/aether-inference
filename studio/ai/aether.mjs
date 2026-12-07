import {corpus, judgments} from './corpus.mjs';
import {benchmark, chunkDocuments, createIndex} from './retrieval.mjs';
import {compareRuns, inspectExtract} from './evaluation.mjs';
import {byId as $, element, readStored, row, saveFile} from './ui.mjs';

const stored = readStored('aether-local-bench-v1', {});
const runs = Object.fromEntries(['baseline', 'candidate'].flatMap(id => {
  const run = stored?.[id];
  return run && Number.isInteger(run.k) && run.k >= 1 && run.k <= 8 &&
    ['recall', 'mrr', 'ndcg', 'p95'].every(key => Number.isFinite(run[key])) ? [[id, run]] : [];
}));
const index = createIndex(chunkDocuments(corpus, 48, 8));
for (const [i, [query]] of judgments.entries()) {
  const option = element('option', query);
  option.value = i;
  $('case').append(option);
}
const percent = n => (n * 100).toFixed(1) + '%';
function showCase() {
  const [query, labels] = judgments[+$('case').value];
  $('inspection').replaceChildren(element('p', 'Judged relevant: ' + labels.join(', '), 'small'));
  for (const profile of ['baseline', 'candidate']) {
    const run = runs[profile];
    const {hits} = index.search(query, {mode: profile === 'baseline' ? 'hybrid' : 'keyword', rerank: profile === 'baseline', k: run?.k ?? +$('k').value});
    $('inspection').append(row(profile === 'baseline' ? 'Baseline · hybrid + reranking' : 'Candidate · keyword',
      hits.map(({chunk}, position) => (position + 1) + ' · ' + chunk.title + (labels.includes(chunk.docId) ? ' · relevant' : '') + '\n' + chunk.text).join('\n\n') || 'No passages returned.'));
  }
}
function render() {
  const table = element('table');
  const headings = table.createTHead().insertRow();
  for (const label of ['Profile', 'Top K', 'Recall', 'MRR', 'nDCG', 'Search p95']) {
    const cell = element('th', label); cell.scope = 'col'; headings.append(cell);
  }
  const body = table.createTBody();
  for (const [id, run] of Object.entries(runs)) {
    const tr = body.insertRow();
    for (const value of [id, run.k, percent(run.recall), run.mrr.toFixed(3), run.ndcg.toFixed(3), run.p95.toFixed(2) + ' ms']) tr.append(element('td', value));
  }
  $('comparison').replaceChildren(table);
  $('comparison').append(element('p', compareRuns(runs.baseline, runs.candidate), 'small'));
  showCase();
}
$('run').onclick = () => {
  const profile = $('profile').value;
  const k = +$('k').value;
  runs[profile] = {...benchmark(index, judgments, {k, mode: profile === 'baseline' ? 'hybrid' : 'keyword', rerank: profile === 'baseline'}), k};
  $('status').textContent = 'Evaluated ' + judgments.length + ' labeled queries.';
  try { localStorage.setItem('aether-local-bench-v1', JSON.stringify(runs)); }
  catch { $('status').textContent += ' Browser storage unavailable.'; }
  render();
};
$('case').onchange = showCase;
$('k').oninput = () => { $('k-value').value = $('k').value; showCase(); };
$('export').onclick = () => saveFile('aether-measured-runs.json', {dataset: 'portfolio-corpus-v1', judgments, runs});
$('verify').onclick = () => { $('result').textContent = inspectExtract($('claim').value, $('evidence').value); };
render();

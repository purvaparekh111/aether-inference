const segmenter = new Intl.Segmenter('en', {granularity: 'sentence'});
const normalize = text => text.normalize('NFKC').toLowerCase().trim().replace(/\s+/g, ' ').replace(/[.!?]+$/, '');
const numbers = text => text.match(/\b\d+(?:[.,]\d+)*\b/g) || [];

export function inspectExtract(claim, evidence) {
  const target = normalize(claim);
  if (!target || !evidence.trim()) return 'Enter a claim and evidence.';
  if ([...segmenter.segment(evidence)].some(({segment}) => normalize(segment) === target)) return 'Supported by exact sentence.';
  const available = new Set(numbers(evidence));
  const missing = [...new Set(numbers(claim).filter(number => !available.has(number)))];
  return missing.length ? 'Review required · unmatched numbers: ' + missing.join(', ') : 'Unverified · no exact sentence matched.';
}

export function compareRuns(baseline, candidate) {
  if (!baseline || !candidate) return 'Run both profiles to compare recall.';
  if (baseline.k !== candidate.k) return 'Use the same Top K in both runs to compare recall.';
  const delta = (candidate.recall - baseline.recall) * 100;
  return (delta < 0 ? 'Recall regression' : 'Recall gate passed') + ' · ' +
    (delta >= 0 ? '+' : '') + delta.toFixed(1) + ' percentage points.';
}

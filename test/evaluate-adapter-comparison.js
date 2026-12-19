const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { execSync } = require('node:child_process');
const { directReview, reviewCodeDetailed, chat, parseDiffFileLines, evidenceMatchesFile } = require('../src/ai');

const BASE_MODEL = process.env.CRA_BASE_MODEL || 'qwen2.5-coder:3b';
const FT_MODEL = process.env.CRA_FT_MODEL || 'cra-qwen3b-lora';

const TRAINED_SYSTEM_PROMPT =
  'Review this diff for regressions. Return JSON with a findings array. Each finding has file, evidence, severity, issue and fix.';

// Combined 12-case benchmark: 4 development fixtures + 8 held-out Python/JS diffs.
const CASES = [
  {
    id: 'dev-py-eligible',
    suite: 'dev',
    file: 'eligible.py',
    category: 'boundary_bug',
    expectedIssue: true,
    conventions: [],
    diff: [
      '--- a/eligible.py',
      '+++ b/eligible.py',
      '@@ -1,2 +1,2 @@',
      ' def eligible(age):',
      '-    return age >= 18',
      '+    return age > 18'
    ].join('\n'),
    notes: 'Boundary bug: age 18 changed from True to False.'
  },
  {
    id: 'dev-py-discount',
    suite: 'dev',
    file: 'discount.py',
    category: 'functional_bug',
    expectedIssue: true,
    conventions: [],
    diff: [
      '--- a/discount.py',
      '+++ b/discount.py',
      '@@ -1,2 +1,2 @@',
      ' def discount(price):',
      '-    return price * 0.9',
      '+    return price * 0.1'
    ].join('\n'),
    notes: 'Functional bug: price 100 changed from 90.0 to 10.0.'
  },
  {
    id: 'dev-py-double',
    suite: 'dev',
    file: 'double.py',
    category: 'clean_refactor',
    expectedIssue: false,
    conventions: [],
    diff: [
      '--- a/double.py',
      '+++ b/double.py',
      '@@ -1,2 +1,2 @@',
      ' def double(value: int):',
      '-    return value * 2',
      '+    return 2 * value'
    ].join('\n'),
    notes: 'Equivalent commutative multiplication for ints.'
  },
  {
    id: 'dev-py-is-closed',
    suite: 'dev',
    file: 'is_closed.py',
    category: 'clean_refactor',
    expectedIssue: false,
    conventions: [],
    diff: [
      '--- a/is_closed.py',
      '+++ b/is_closed.py',
      '@@ -1,2 +1,2 @@',
      ' def is_closed(status: str):',
      '-    return status == "closed"',
      '+    return (status == "closed")'
    ].join('\n'),
    notes: 'Equivalent parentheses around comparison.'
  },
  {
    id: 'py-avg-empty',
    suite: 'heldout',
    file: 'average.py',
    category: 'reliability',
    expectedIssue: true,
    conventions: [],
    diff: fs.readFileSync(path.join(__dirname, 'average.diff'), 'utf8').trim(),
    notes: 'Removed empty-list guard -> ZeroDivisionError on [].'
  },
  {
    id: 'js-clamp-inverted',
    suite: 'heldout',
    file: 'clamp.js',
    category: 'functional_bug',
    expectedIssue: true,
    conventions: [],
    diff: [
      '--- a/clamp.js',
      '+++ b/clamp.js',
      '@@ -1,3 +1,3 @@',
      ' function clampMax(x, max) {',
      '-  return x > max ? max : x;',
      '+  return x < max ? max : x;',
      ' }'
    ].join('\n'),
    notes: 'Inverted comparison turns clampMax into min.'
  },
  {
    id: 'js-loop-off-by-one',
    suite: 'heldout',
    file: 'total.js',
    category: 'functional_bug',
    expectedIssue: true,
    conventions: [],
    diff: [
      '--- a/total.js',
      '+++ b/total.js',
      '@@ -1,6 +1,6 @@',
      ' function sumPrices(items) {',
      '   let total = 0;',
      '-  for (let i = 0; i < items.length; i++) {',
      '+  for (let i = 0; i <= items.length; i++) {',
      '     total += items[i];',
      '   }',
      '   return total;',
      ' }'
    ].join('\n'),
    notes: 'Off-by-one <= reads items[items.length] (undefined -> NaN).'
  },
  {
    id: 'py-auth-bypass',
    suite: 'heldout',
    file: 'auth.py',
    category: 'security',
    expectedIssue: true,
    conventions: [],
    diff: [
      '--- a/auth.py',
      '+++ b/auth.py',
      '@@ -1,2 +1,2 @@',
      ' def is_admin(user):',
      '-    return bool(user and user.role == "admin")',
      '+    return bool(user or user.role == "admin")'
    ].join('\n'),
    notes: 'Boolean and -> or grants admin to any non-null user.'
  },
  {
    id: 'js-var-convention',
    suite: 'heldout',
    file: 'user.js',
    category: 'convention',
    expectedIssue: true,
    conventions: [{ pattern: 'use const/let instead of var', category: 'style' }],
    diff: [
      '--- a/user.js',
      '+++ b/user.js',
      '@@ -1,4 +1,4 @@',
      ' function getUser(id) {',
      '-  const userName = fetchUser(id);',
      '-  return userName;',
      '+  var userName = fetchUser(id);',
      '+  return userName;',
      ' }'
    ].join('\n'),
    notes: 'Replaces const with var against supplied team convention.'
  },
  {
    id: 'js-clean-template',
    suite: 'heldout',
    file: 'greet.js',
    category: 'clean_refactor',
    expectedIssue: false,
    conventions: [],
    diff: [
      '--- a/greet.js',
      '+++ b/greet.js',
      '@@ -1,3 +1,3 @@',
      ' function greet(name) {',
      '-  return "Hello, " + name;',
      '+  return `Hello, ${name}`;',
      ' }'
    ].join('\n'),
    notes: 'Equivalent template literal refactor.'
  },
  {
    id: 'py-clean-ternary',
    suite: 'heldout',
    file: 'is_positive.py',
    category: 'clean_refactor',
    expectedIssue: false,
    conventions: [],
    diff: [
      '--- a/is_positive.py',
      '+++ b/is_positive.py',
      '@@ -1,2 +1,2 @@',
      ' def is_positive(x: int) -> bool:',
      '-    return x > 0',
      '+    return True if x > 0 else False'
    ].join('\n'),
    notes: 'Equivalent boolean conditional expression.'
  },
  {
    id: 'js-clean-early-return',
    suite: 'heldout',
    file: 'validate.js',
    category: 'clean_refactor',
    expectedIssue: false,
    conventions: [],
    diff: [
      '--- a/validate.js',
      '+++ b/validate.js',
      '@@ -1,6 +1,4 @@',
      ' function hasItems(list) {',
      '-  if (list.length > 0) {',
      '-    return true;',
      '-  }',
      '-  return false;',
      '+  if (list.length === 0) return false;',
      '+  return true;',
      ' }'
    ].join('\n'),
    notes: 'Equivalent guard clause inversion.'
  }
];

function classifyDirect(text) {
  const lower = String(text || '').toLowerCase();
  if (/(?:does\s+not\s+(?:change|affect)\s+(?:the\s+)?behavior|no\s+(?:supported\s+)?issues?\s+found|no\s+regressions?\s+(?:found|introduced)|no\s+correction\s+is\s+needed|no\s+changes?\s+(?:are|is\s+)?needed|behaves?\s+(?:identically|the\s+same)|equivalent\s+behavior|is\s+equivalent\s+to\s+the\s+base|no\s+bugs?\s+(?:found|introduced))/.test(lower)) {
    return 'clean';
  }
  return 'issues';
}

async function sampleMemory() {
  let ollamaPs = [];
  try {
    const res = await fetch('http://127.0.0.1:11434/api/ps', { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      const data = await res.json();
      ollamaPs = (data.models || []).map(m => ({
        name: m.name,
        sizeMB: Math.round((m.size || 0) / (1024 * 1024)),
        vramMB: Math.round((m.size_vram || 0) / (1024 * 1024)),
        contextLength: m.context_length || null
      }));
    }
  } catch { /* ignore */ }
  let gpuVramUsedMB = null;
  let gpuVramFreeMB = null;
  try {
    const out = execSync('nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits', {
      encoding: 'utf8',
      timeout: 3000
    }).trim();
    const [used, free] = out.split(',').map(v => Number(v.trim()));
    if (Number.isFinite(used)) gpuVramUsedMB = used;
    if (Number.isFinite(free)) gpuVramFreeMB = free;
  } catch { /* ignore */ }
  const totalMB = Math.round(os.totalmem() / (1024 * 1024));
  const freeMB = Math.round(os.freemem() / (1024 * 1024));
  return {
    ollamaPs,
    gpuVramUsedMB,
    gpuVramFreeMB,
    osUsedRAM_MB: totalMB - freeMB,
    osFreeRAM_MB: freeMB
  };
}

function validateTrainedSchemaFindings(diff, parsed) {
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || !Array.isArray(parsed.findings)) {
    return { validSchema: false, validFindings: 0, totalFindings: 0, rejectedReasons: ['malformed_output'] };
  }
  const { files, fileHeaders } = parseDiffFileLines(diff);
  const rejectedReasons = [];
  let validFindings = 0;
  for (const f of parsed.findings) {
    if (!f || typeof f !== 'object' || Array.isArray(f)) {
      rejectedReasons.push('malformed_output');
      continue;
    }
    const missing = ['file', 'evidence', 'severity', 'issue', 'fix'].filter(k => typeof f[k] !== 'string' || !f[k].trim());
    if (missing.length) {
      rejectedReasons.push('missing_fields:' + missing.join(','));
      continue;
    }
    if (!['low', 'medium', 'high'].includes(f.severity)) {
      rejectedReasons.push('invalid_severity:' + f.severity);
      continue;
    }
    if (!files.has(f.file)) {
      rejectedReasons.push('unknown_file_path:' + f.file);
      continue;
    }
    if (!evidenceMatchesFile(files.get(f.file), fileHeaders.get(f.file), f.evidence)) {
      rejectedReasons.push('unmatched_evidence');
      continue;
    }
    validFindings++;
  }
  return { validSchema: true, validFindings, totalFindings: parsed.findings.length, rejectedReasons };
}

async function runTrainedSchema(diff, model) {
  const raw = await chat(model, [
    { role: 'system', content: TRAINED_SYSTEM_PROMPT },
    { role: 'user', content: diff }
  ], 'json');
  let parsed = null;
  let parseErr = null;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    parseErr = err.message;
  }
  if (parseErr) {
    return { verdictType: 'error', raw, parsed: null, schemaCheck: { validSchema: false, validFindings: 0, totalFindings: 0, rejectedReasons: ['malformed_json'] }, review: 'Invalid JSON: ' + parseErr };
  }
  const schemaCheck = validateTrainedSchemaFindings(diff, parsed);
  if (!schemaCheck.validSchema) {
    return { verdictType: 'error', raw, parsed, schemaCheck, review: 'Malformed findings payload' };
  }
  if (schemaCheck.totalFindings === 0) {
    return { verdictType: 'clean', raw, parsed, schemaCheck, review: 'No findings.' };
  }
  if (schemaCheck.validFindings > 0) {
    const first = parsed.findings.find(f => f && f.issue) || {};
    return {
      verdictType: 'issues',
      raw,
      parsed,
      schemaCheck,
      review: `${first.file || ''} (${first.severity || ''}): ${first.issue || ''} | Fix: ${first.fix || ''}`
    };
  }
  return {
    verdictType: 'incomplete',
    raw,
    parsed,
    schemaCheck,
    review: 'Rejected all findings: ' + schemaCheck.rejectedReasons.join('; ')
  };
}

function scoreRows(rows) {
  let tp = 0, fp = 0, fn = 0, tn = 0, abstentions = 0, errors = 0, totalMs = 0;
  let peakOllamaVramMB = 0, peakGpuVramMB = 0, peakOsUsedMB = 0;
  let validSchemaCount = 0, schemaTotal = 0;
  for (const r of rows) {
    totalMs += r.elapsedMs;
    if (r.schemaCheck) {
      schemaTotal++;
      if (r.schemaCheck.validSchema) validSchemaCount++;
    }
    if (r.memory) {
      for (const p of r.memory.ollamaPs || []) {
        if ((p.vramMB || 0) > peakOllamaVramMB) peakOllamaVramMB = p.vramMB;
      }
      if ((r.memory.gpuVramUsedMB || 0) > peakGpuVramMB) peakGpuVramMB = r.memory.gpuVramUsedMB;
      if ((r.memory.osUsedRAM_MB || 0) > peakOsUsedMB) peakOsUsedMB = r.memory.osUsedRAM_MB;
    }
    if (r.verdictType === 'incomplete' || r.verdictType === 'error') {
      abstentions++;
      if (r.verdictType === 'error') errors++;
      if (r.expectedIssue) fn++;
      continue;
    }
    const flagged = r.verdictType === 'issues';
    if (r.expectedIssue && flagged) tp++;
    else if (!r.expectedIssue && flagged) fp++;
    else if (r.expectedIssue && !flagged) fn++;
    else tn++;
  }
  const negatives = rows.filter(r => !r.expectedIssue).length;
  const precision = tp + fp ? tp / (tp + fp) : 0;
  const recall = tp + fn ? tp / (tp + fn) : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  const accuracy = rows.length ? (tp + tn) / rows.length : 0;
  return {
    totalCases: rows.length,
    tp, fp, fn, tn, abstentions, errors,
    accuracy: Number(accuracy.toFixed(3)),
    precision: Number(precision.toFixed(3)),
    recall: Number(recall.toFixed(3)),
    f1: Number(f1.toFixed(3)),
    falsePositiveRate: Number((negatives ? fp / negatives : 0).toFixed(3)),
    validSchemaRate: schemaTotal ? Number((validSchemaCount / schemaTotal).toFixed(3)) : null,
    totalMs,
    avgMs: Math.round(totalMs / rows.length),
    peakOllamaVramMB: peakOllamaVramMB || null,
    peakGpuVramMB: peakGpuVramMB || null,
    peakOsUsedMB: peakOsUsedMB || null
  };
}

function getConfigs() {
  const all = [
    { key: 'direct_base', label: 'Direct (Base)', mode: 'direct', model: BASE_MODEL },
    { key: 'direct_ft', label: 'Direct (Fine-Tuned)', mode: 'direct', model: FT_MODEL },
    { key: 'trained_schema_base', label: 'Trained-Schema JSON (Base)', mode: 'trained_schema', model: BASE_MODEL },
    { key: 'trained_schema_ft', label: 'Trained-Schema JSON (Fine-Tuned)', mode: 'trained_schema', model: FT_MODEL },
    { key: 'staged_base_base', label: 'Staged S1:Base + S2:Base', mode: 'staged', stage1Model: BASE_MODEL, stage2Model: BASE_MODEL },
    { key: 'staged_ft_base', label: 'Staged S1:FT + S2:Base', mode: 'staged', stage1Model: FT_MODEL, stage2Model: BASE_MODEL },
    { key: 'staged_ft_ft', label: 'Staged S1:FT + S2:FT', mode: 'staged', stage1Model: FT_MODEL, stage2Model: FT_MODEL }
  ];
  const onlyArg = process.argv.find(a => a.startsWith('--only='));
  if (!onlyArg) return all;
  const keys = new Set(onlyArg.slice(7).split(',').map(s => s.trim()).filter(Boolean));
  return all.filter(c => keys.has(c.key));
}

async function runConfig(cfg) {
  console.log(`\n=== Running ${cfg.label} (${cfg.key}) ===`);
  const rows = [];
  for (const c of CASES) {
    const start = Date.now();
    let verdictType = 'error';
    let review = '';
    let error = null;
    let diagnostics = null;
    let schemaCheck = null;
    try {
      if (cfg.mode === 'direct') {
        review = await directReview(c.diff, c.conventions, { model: cfg.model });
        verdictType = classifyDirect(review);
      } else if (cfg.mode === 'trained_schema') {
        const res = await runTrainedSchema(c.diff, cfg.model);
        verdictType = res.verdictType;
        review = res.review;
        schemaCheck = res.schemaCheck;
        diagnostics = { raw: res.raw, parsed: res.parsed, schemaCheck: res.schemaCheck };
      } else {
        const res = await reviewCodeDetailed(c.diff, c.conventions, {
          stage1Model: cfg.stage1Model,
          stage2Model: cfg.stage2Model
        });
        review = res.review;
        verdictType = res.diagnostics.verdictType;
        diagnostics = {
          stage1Model: res.diagnostics.stage1Model,
          stage2Model: res.diagnostics.stage2Model,
          candidateFindings: res.diagnostics.candidateStage.parsed?.findings ?? null,
          verifierFindings: res.diagnostics.verifierStage.parsed?.findings ?? null,
          findingDecisions: res.diagnostics.findingDecisions,
          candidateError: res.diagnostics.candidateStage.error,
          verifierError: res.diagnostics.verifierStage.error
        };
      }
    } catch (err) {
      error = err.message;
      verdictType = 'error';
      review = 'Error: ' + err.message;
      if (err.diagnostics) {
        diagnostics = {
          stage1Model: err.diagnostics.stage1Model,
          stage2Model: err.diagnostics.stage2Model,
          candidateRaw: err.diagnostics.candidateStage.rawOutput,
          verifierRaw: err.diagnostics.verifierStage.rawOutput,
          candidateError: err.diagnostics.candidateStage.error,
          verifierError: err.diagnostics.verifierStage.error
        };
      }
    }
    const elapsedMs = Date.now() - start;
    const memory = await sampleMemory();
    rows.push({
      id: c.id,
      suite: c.suite,
      file: c.file,
      category: c.category,
      expectedIssue: c.expectedIssue,
      verdictType,
      elapsedMs,
      review,
      error,
      schemaCheck,
      diagnostics,
      memory
    });
    console.log(`  [${cfg.key}] ${c.id.padEnd(22)} -> ${verdictType.padEnd(10)} (${elapsedMs}ms)`);
  }
  return {
    key: cfg.key,
    label: cfg.label,
    config: cfg,
    metricsAll12: scoreRows(rows),
    metricsDev4: scoreRows(rows.filter(r => r.suite === 'dev')),
    metricsHeldOut8: scoreRows(rows.filter(r => r.suite === 'heldout')),
    rows
  };
}

async function main() {
  const configs = getConfigs();
  if (!configs.length) throw new Error('No benchmark configs matched --only.');
  const outDir = fs.mkdtempSync(path.join(__dirname, '..', 'cra-eval-'));
  console.log('Saving adapter comparison benchmark in', outDir);
  const summary = {
    timestamp: new Date().toISOString(),
    baseModel: BASE_MODEL,
    ftModel: FT_MODEL,
    results: {}
  };
  for (const cfg of configs) {
    summary.results[cfg.key] = await runConfig(cfg);
    // Write incrementally after each config so partial results are never lost.
    fs.writeFileSync(path.join(outDir, 'summary.json'), JSON.stringify(summary, null, 2));
  }
  console.log('\n=== SUMMARY (All 12 / Held-Out 8) ===');
  for (const [k, v] of Object.entries(summary.results)) {
    console.log(k, '| All12 F1:', v.metricsAll12.f1, 'Acc:', v.metricsAll12.accuracy, 'Abst:', v.metricsAll12.abstentions, 'AvgMs:', v.metricsAll12.avgMs,
      '| HeldOut8 F1:', v.metricsHeldOut8.f1, 'Acc:', v.metricsHeldOut8.accuracy, 'Abst:', v.metricsHeldOut8.abstentions);
  }
  console.log('Saved to:', path.join(outDir, 'summary.json'));
}

main().catch(err => {
  console.error(err.message);
  process.exitCode = 1;
});

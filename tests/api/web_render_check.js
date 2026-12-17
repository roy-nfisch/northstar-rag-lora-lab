const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  children = [];
  attributes = {};
  setAttribute(name, value) { this.attributes[name] = value; }
  append(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
}

const nodes = new Map();
const context = vm.createContext({
  document: {
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, new Element());
      return nodes.get(selector);
    },
    querySelectorAll: () => [],
    createElement: () => new Element(),
  },
  window: { addEventListener() {} },
  location: { hash: '' },
  // Leave the startup fetch pending; this test calls the real results renderer.
  fetch: () => new Promise(() => {}),
});

vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
const answer = {status: 'abstained', text: 'No evidence', seconds: 0};
const run = {
  settings: {top_k: 3, min_score: 0.4},
  retrieval: {recall: null, reciprocal_rank: null},
  aggregate: {baseline: {decision_accuracy: 1}, hybrid: {decision_accuracy: 1}},
  rows: [{
    question: 'An unsupported question',
    expected_sources: [],
    systems: {baseline: answer, hybrid: answer},
    hits: [],
  }],
};

context.results(run);
const scores = nodes.get('#scores');
assert(scores.children.some(child => child.textContent === 'Document recall@3: N/A · MRR: N/A'));
assert(scores.children.some(child => child.children.some(node => node.textContent === 'decision accuracy: 1.000')));
assert(scores.children.some(child => child.children.some(node => node.textContent === 'An unsupported question')));

context.results({...run, stale: true});
assert(scores.children.some(child => child.textContent.includes('scores are out of date')));

context.results({...run, retrieval: {recall: 0.75, reciprocal_rank: 0.5}});
assert(scores.children.some(child => child.textContent === 'Document recall@3: 0.75 · MRR: 0.50'));

assert(!scores.children.some(child => child.textContent.includes('scores are out of date')));

const replies = new Element();
context.replies(replies, {
  baseline: {status: 'rejected', raw: 'PRIVATE REPLY', text: '', seconds: 0,
    reason: 'generation reached token limit'},
  hybrid: {status: 'rejected', text: '', seconds: 0,
    reason: 'missing or unrecognised citation'},
});
const warnings = replies.children.flatMap(card => card.children).filter(node => node.attributes.role === 'alert');
assert.equal(warnings.length, 2);
assert(warnings[0].textContent.includes('hidden because it was incomplete'));
assert(warnings[1].textContent.includes('missing or unrecognised citation'));
assert(!JSON.stringify(replies).includes('PRIVATE REPLY'));

async function checkFormErrors() {
  const calls = [];
  let incomplete = false;
  context.fetch = async path => {
    calls.push(path);
    if (path === '/api/workspace') {
      return {ok: true, json: async () => ({trained: false, incomplete})};
    }
    return {ok: false, json: async () => ({detail: 'Training failed'})};
  };
  vm.runInContext('workspace = {trained: false, incomplete: false}', context);
  await nodes.get('#train').onclick();
  assert.equal(nodes.get('#train').disabled, false);
  assert.equal(nodes.get('#status').textContent, 'Training failed');

  incomplete = true;
  await nodes.get('#train').onclick();
  assert.equal(nodes.get('#train').disabled, true);
  assert.equal(nodes.get('#evaluate').disabled, true);
  assert.match(nodes.get('#status').textContent, /new artifact directory/i);

  const before = calls.length;
  nodes.get('#question').value = '    ';
  nodes.get('form').onsubmit({preventDefault() {}});
  assert.equal(calls.length, before);
  assert.match(nodes.get('#status').textContent, /enter a question/i);

  context.fetch = async () => { throw new Error('Offline'); };
  await nodes.get('#train').onclick();
  assert.equal(nodes.get('#train').disabled, true);
  assert.equal(nodes.get('#evaluate').disabled, true);
  assert.match(nodes.get('#status').textContent, /reload the page/i);

  vm.runInContext('workspace = {trained: true, serve_only: true}', context);
  await context.run('Serving', async () => {});
  assert.equal(nodes.get('#train').disabled, true);
  assert.equal(nodes.get('#evaluate').disabled, true);
}

checkFormErrors().catch(error => {console.error(error); process.exitCode = 1;});

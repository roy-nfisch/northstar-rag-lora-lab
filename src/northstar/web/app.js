const $ = selector => document.querySelector(selector);
const status = $('#status');
const labels = {baseline:'Baseline RAG', hybrid:'RAG + LoRA'};
let workspace;

function showView() {
  const view = ['ask','cases','evaluation','index'].find(id => location.hash === '#'+id) || 'ask';
  for (const section of document.querySelectorAll('section')) section.hidden = section.id !== view;
  for (const link of document.querySelectorAll('nav a')) {
    if (link.hash === '#'+view) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  }
}
window.addEventListener('hashchange', showView);
showView();

function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}

async function api(path, body) {
  const response = await fetch('/api/'+path, body ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  } : {});
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Request failed. Check the server log.');
  }
  return response.json();
}

function passage(parent, chunk, score) {
  const card = add(parent,'article','');
  add(card,'small',chunk.document_id+' · passage '+chunk.position+(score == null ? '' : ' · '+score.toFixed(3)));
  add(card,'h2',chunk.title);
  add(card,'p',chunk.text);
}

function replies(parent, answers, warning) {
  for (const [mode, label] of Object.entries(labels)) {
    const answer = answers[mode];
    const card = add(parent,'article','');
    add(card,'h2',label);
    if (!answer) {add(card,'p',warning || 'Train the adapter in Evaluation to compare replies.');continue;}
    add(card,'small',answer.status+' · '+Math.round(answer.seconds*1000)+' ms');
    if (answer.status === 'rejected') {
      const message = answer.reason === 'generation reached token limit'
        ? 'Reply stopped at the token limit and was hidden because it was incomplete.'
        : 'Reply was hidden because it failed a check: '+answer.reason+'.';
      const warning = add(card,'p','⚠ '+message);
      warning.className = 'reply-warning';
      warning.setAttribute('role','alert');
    } else {
      add(card,'p',answer.text || answer.reason);
    }
    if (answer.status === 'abstained' && answer.reason) add(card,'small',answer.reason);
  }
}

function results(run) {
  const panel = $('#scores');
  panel.replaceChildren();
  if (!run) {add(panel,'p','No saved comparison yet.');return;}
  if (run.stale) add(panel,'strong','Previous setup — these scores are out of date. Restart after policy or case edits, then run a new comparison.');
  add(panel,'p','Adapter: '+(run.adapter_id?.slice(0,12) || 'unverified')+' · Top '+run.settings.top_k+' · Threshold '+run.settings.min_score);
  add(panel,'h2','Last saved run · '+run.rows.length+' questions');
  const displayMetric = value => value == null ? 'N/A' : value.toFixed(2);
  add(panel,'p','Document recall@'+run.settings.top_k+': '+displayMetric(run.retrieval.recall)+' · MRR: '+displayMetric(run.retrieval.reciprocal_rank));
  add(panel,'p','Decision accuracy checks answer vs. abstain, not factual correctness.');
  for (const [mode, score] of Object.entries(run.aggregate)) {
    const card = add(panel,'article','');
    add(card,'h2',labels[mode]);
    add(card,'p',Object.entries(score).map(([key,value]) => key.replaceAll('_',' ')+': '+value.toFixed(3)).join('\n'));
  }
  for (const row of run.rows) {
    const item = add(panel,'details','');
    add(item,'summary',row.question);
    add(item,'p','Expected: '+(row.expected_sources.join(', ') || 'abstain'));
    replies(item,row.systems);
    for (const hit of row.hits) passage(item,hit.chunk,hit.score);
  }
}

function choose(item) {
  location.hash = 'ask';
  $('#question').value = item.question;
  $('#answers').replaceChildren();
  $('#hits').replaceChildren();
}

async function run(message, action) {
  status.textContent = message;
  for (const button of document.querySelectorAll('button')) button.disabled = true;
  $('#question').readOnly = true;
  try {
    await action();
    status.textContent = workspace.trained ? 'Local · Adapter files found' : workspace.incomplete ? 'Incomplete adapter · Choose a new artifact directory and restart' : 'Local · Baseline only';
  } catch (error) {status.textContent = error.message;}
  finally {
    for (const button of document.querySelectorAll('button')) button.disabled = !workspace;
    $('#question').readOnly = false;
    $('#train').disabled = !workspace || workspace.serve_only || workspace.trained || workspace.incomplete;
    $('#evaluate').disabled = !workspace?.trained || workspace.serve_only;
  }
}

$('form').onsubmit = event => {
  event.preventDefault();
  const question = $('#question').value.trim();
  if (!question) {
    status.textContent = 'Enter a question before comparing replies.';
    return;
  }
  $('#answers').replaceChildren();
  $('#hits').replaceChildren();
  run('Looking up policies and generating replies…',async () => {
    const result = await api('ask',{question});
    add($('#answers'),'p',question);
    replies($('#answers'),result.answers,result.warning);
    for (const hit of result.evidence) passage($('#hits'),hit.chunk,hit.score);
  });
};
$('#sample').onclick = () => choose(workspace.cases[Math.floor(Math.random()*workspace.cases.length)]);
$('#train').onclick = () => run('Training locally…',async () => {
  let info;
  try {
    info = await api('train',{});
  } catch (error) {
    // Training may have created only part of the adapter directory.
    workspace = await api('workspace').catch(() => null);
    if (!workspace) {
      throw new Error('Could not check the adapter after training. Reload the page.');
    }
    if (workspace.incomplete) {
      throw new Error('Incomplete adapter. Choose a new artifact directory and restart.');
    }
    throw error;
  }
  workspace.trained = true;
  $('#scores').replaceChildren();
  $('#answers').replaceChildren();
  $('#hits').replaceChildren();
  add($('#scores'),'p','Trained on '+info.examples+' examples in '+info.seconds.toFixed(1)+' seconds.');
});
$('#evaluate').onclick = () => run('Comparing both systems…',async () => results(await api('evaluate',{})));
run('Loading policies…',async () => {
  workspace = await api('workspace');
  $('#settings').textContent = 'Top '+workspace.top_k+' · Minimum top score '+workspace.threshold;
  if (workspace.serve_only) $('#settings').textContent += ' · Serving only: train and compare on the host';
  for (const item of workspace.cases) {
    const card = add($('#questions'),'article','');
    add(card,'h2',item.question);
    add(card,'p','Expected: '+(item.expected_sources.join(', ') || 'abstain'));
    add(card,'button','Try question').onclick = () => choose(item);
  }
  for (const chunk of workspace.chunks) passage($('#chunks'),chunk);
  results(await api('results'));
});

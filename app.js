const el = s => document.querySelector(s);
const text = el('#text'), mirror = el('#mirror'), list = el('ol');
const examples = [
  text.value,
  'The capital of France is [MASK].',
  'She poured the coffee into a [MASK].',
  'I put the book back on the [MASK].',
  'The [MASK] barked at the mailman.',
  'The scientist looked through the [MASK] at the stars.'
];
let example = 0, revision = 0;

function reset(message = '') {
  revision++;
  el('#predict').disabled = false;
  list.replaceChildren();
  el('#count').textContent = '';
  el('#message').textContent = message;
}
function highlight() {
  mirror.replaceChildren();
  text.value.split(/(\[MASK\])/).forEach(part => {
    if (part !== '[MASK]') return mirror.append(part);
    const mark = document.createElement('mark');
    mark.textContent = part;
    mirror.append(mark);
  });
  mirror.append('\n');
  mirror.scrollTop = text.scrollTop;
}
text.oninput = () => {
  highlight();
  reset('Click Predict to see the new scores.');
};
text.onscroll = () => { mirror.scrollTop = text.scrollTop; };
text.onkeydown = e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    el('#predict').click();
  }
};
el('#mask').onclick = () => {
  const {selectionStart:a, selectionEnd:b, value} = text;
  text.focus();
  if (a === b && value.includes('[MASK]')) {
    const start = value.indexOf('[MASK]');
    text.setSelectionRange(start, start + 6);
    el('#message').textContent = 'The existing mask is selected. Use one mask per sentence.';
    return;
  }
  const before = value.slice(0, a), after = value.slice(b);
  const insertion = (/\w$/.test(before) ? ' ' : '') + '[MASK]' + (/^\w/.test(after) ? ' ' : '');
  text.setRangeText(insertion, a, b, 'end');
  text.oninput();
};
el('#example').onclick = () => {
  example = (example + 1) % examples.length;
  text.value = examples[example];
  text.scrollTop = 0;
  highlight();
  predict();
};

function showRow({token, probability}, i) {
  const row = document.createElement('li');
  const rank = document.createElement('span'), word = document.createElement('b');
  const bar = document.createElement('progress'), score = document.createElement('span');
  rank.textContent = String(i + 1).padStart(2, '0');
  word.textContent = token;
  bar.setAttribute('aria-hidden', 'true');
  bar.value = probability;
  score.textContent = probability < .0001 ? '<0.01%' : (probability * 100).toFixed(2) + '%';
  row.append(rank, word, bar, score);
  list.append(row);
}
async function predict() {
  if (text.value.split('[MASK]').length !== 2)
    return reset('Use exactly one [MASK]. Select a word and click Insert mask.');
  reset('Predicting…');
  const request = revision;
  el('#predict').disabled = true;
  try {
    const response = await fetch('/predict', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text:text.value}), signal:AbortSignal.timeout(15000)
    });
    const data = await response.json();
    if (request !== revision) return;
    if (!response.ok) return reset(data.error || 'Check the sentence and try again.');
    el('#status').textContent = data.demo ? 'Synthetic demo' : 'Local · ' + data.device;
    el('#backend').textContent = data.demo ? 'Synthetic fixture · not BERT' : 'BERT Base Uncased';
    el('#dimensions').textContent = data.demo ? 'No model loaded' : `${data.layers} layers · ${data.limit} tokens · ${data.vocab_size} vocabulary`;
    el('#status').className = 'ready';
    el('#message').textContent = data.demo ? 'Synthetic fixture scores only. No BERT model was loaded.' : '';
    el('#count').textContent = data.predictions.length + ' results';
    data.predictions.forEach(showRow);
  } catch {
    if (request !== revision) return;
    el('#status').textContent = 'Unavailable';
    el('#status').className = '';
    reset('Could not reach the local lab. Check the server and try again.');
  } finally {
    if (request === revision) el('#predict').disabled = false;
  }
}
el('#predict').onclick = predict;
el('#guide').onclick = () => el('dialog').showModal();
el('#close').onclick = () => el('dialog').close();
highlight();
predict();

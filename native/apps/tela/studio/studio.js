// tela studio page. Talks only to the /studio/* routes of `tela serve` (apps/h3/studio_routes.cpp);
// the request body is the page state that studio::to_job (apps/h3/studio_store.cpp) turns into a render.
'use strict';

const $ = (id) => document.getElementById(id);
const BUSY = new Set(['starting', 'waiting', 'encoding', 'sampling', 'decoding']);
const ORDER = ['idle', 'starting', 'waiting', 'encoding', 'sampling', 'decoding', 'done'];
const after = (phase, stage) => ORDER.indexOf(phase) > ORDER.indexOf(stage);
const QUANT_PARTS = ['dit', 'text', 'vae-video-dec', 'attn-dense', 'attn-sparse'];
const MAX_UPLOAD = 2 * 1024 * 1024 * 1024;  // the server's /studio/upload limit
const TAG = { picture: 'Picture', video: 'Video', audio: 'Audio' };
const EXT_KIND = {
  png: 'picture', jpg: 'picture', jpeg: 'picture', webp: 'picture',
  mp4: 'video', mov: 'video', webm: 'video', mkv: 'video',
  wav: 'audio', mp3: 'audio', flac: 'audio', ogg: 'audio', m4a: 'audio',
};

const page = {
  caps: null,
  models: { checkpoints: [], loras: [] },
  chips: [],                                   // {key, id, kind, name, size, status: uploading|ready|error|missing, error}
  slots: { first_frame: null, last_frame: null },  // {id, name, status, error}
  names: loadNames(),                          // ref id -> original file name, for chip labels after a reload
  phase: 'idle',
  phaseIndex: 0,
  pending: '',                                 // output name of the render this page started or reattached to
  shown: '',                                   // output name on display in #preview
  frameSeq: -1,                                // -1 until the first poll
  stepMark: null,
  posting: false,
  polling: false,
};
let chipKey = 0;
let slotTarget = 'first_frame';

// ---------- small helpers ----------

function loadNames() {
  try { return JSON.parse(localStorage.getItem('tela-studio-names') || '{}'); } catch { return {}; }
}

function rememberName(id, name) {
  page.names[id] = name;
  try { localStorage.setItem('tela-studio-names', JSON.stringify(page.names)); } catch { /* private mode */ }
}

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  for (const c of children) node.append(c);
  return node;
}

function baseName(path) { return String(path || '').split(/[\\/]/).pop(); }
function extOf(name) { return baseName(name).split('.').pop().toLowerCase(); }
function isImage(name) { return EXT_KIND[extOf(name)] === 'picture'; }
function gb(mb) { return (mb / 1024).toFixed(1); }
function seconds(ms) { return ms >= 0 ? (ms / 1000).toFixed(1) + ' s' : '--'; }
function outputUrl(name) { return '/studio/output/' + encodeURIComponent(name); }

function errorText(body, status) {
  return (body && body.error && body.error.message) || `HTTP ${status}`;
}

async function getJson(url) {
  const res = await fetch(url, { cache: 'no-store' });
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new Error(errorText(body, res.status));
  return body;
}

function showError(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}

function insertAtCaret(text) {
  const box = $('prompt');
  const start = box.selectionStart ?? box.value.length;
  const end = box.selectionEnd ?? start;
  box.setRangeText(text, start, end, 'end');
  box.focus();
}

// ---------- references ----------

function tagged() { return page.chips.filter((c) => c.status !== 'error'); }  // failed uploads take no number

function chipTag(chip) {
  const n = tagged().filter((c) => c.kind === chip.kind).indexOf(chip) + 1;
  return `<${TAG[chip.kind] || 'Ref'} ${n}>`;
}

function slotsUsed() {
  return !$('frame-slots').hidden && !!(page.slots.first_frame || page.slots.last_frame);
}

async function upload(file) {  // -> {id, kind}; throws with the text the chip shows
  if (file.size > MAX_UPLOAD) throw new Error('file over 2 GiB');
  let res;
  try {
    res = await fetch('/studio/upload', {
      method: 'POST',
      headers: { 'X-Filename': encodeURIComponent(file.name), 'Content-Type': 'application/octet-stream' },
      body: file,
    });
  } catch {
    throw new Error('upload failed (network error)');
  }
  const body = await res.json().catch(() => null);
  if (res.status === 413) throw new Error('file over 2 GiB');
  if (!res.ok) throw new Error(errorText(body, res.status));
  rememberName(body.id, file.name);
  return body;
}

function addFiles(files) {
  for (const file of files) {
    const kind = EXT_KIND[extOf(file.name)];
    const chip = { key: ++chipKey, id: '', kind: kind || 'picture', name: file.name, size: '', status: 'uploading', error: '' };
    page.chips.push(chip);
    if (!kind) {  // checked here too: the server may close before a browser reads its 400 body
      Object.assign(chip, { status: 'error', error: 'unsupported file type' });
      continue;
    }
    upload(file).then((r) => {
      chip.id = r.id;
      chip.kind = r.kind;
      chip.status = 'ready';
    }, (e) => {
      chip.status = 'error';
      chip.error = e.message;
    }).finally(renderChips);
  }
  renderChips();
}

function renderChips() {
  const list = $('chips');
  list.replaceChildren();
  const off = slotsUsed();
  for (const chip of page.chips) {
    const node = el('div', { className: `chip ${chip.kind} ${chip.status}`, title: chip.error || chip.name });
    if (off && chip.kind !== 'audio') node.classList.add('off');
    node.append(el('span', { className: 'tag', textContent: chipTag(chip) }),
                el('span', { className: 'name', textContent: chip.status === 'missing' ? `${chip.name} (missing)` : chip.name }));
    if (chip.status === 'error') node.append(el('span', { className: 'err', textContent: chip.error }));
    if (chip.kind !== 'audio' && chip.status !== 'error') {
      const size = el('input', { value: chip.size, placeholder: 'size', title: 'WxH or 0.92mp; empty keeps the default' });
      size.addEventListener('input', () => { chip.size = size.value; });
      size.addEventListener('click', (e) => e.stopPropagation());
      node.append(size);
    }
    const x = el('button', { type: 'button', className: 'link x', textContent: '×', title: 'remove' });
    x.addEventListener('click', (e) => {
      e.stopPropagation();
      page.chips = page.chips.filter((c) => c !== chip);
      renderChips();
    });
    node.append(x);
    node.addEventListener('click', () => { if (chip.status !== 'error') insertAtCaret(chipTag(chip)); });
    if (chip.status === 'error') node.querySelector('.tag').textContent = 'not added';
    list.append(node);
  }
  updateRender();
}

function renderSlots() {
  for (const key of ['first_frame', 'last_frame']) {
    const node = $(key.replace('_', '-'));
    const slot = page.slots[key];
    node.classList.toggle('filled', !!slot);
    const label = node.querySelector('.slot-name');
    label.replaceChildren();
    if (!slot) {
      label.textContent = 'drop a picture';
      continue;
    }
    const text = slot.status === 'uploading' ? `${slot.name} ...` : slot.status === 'error' ? slot.error : slot.name;
    label.append(el('span', { className: slot.status === 'missing' ? 'err' : 'v', textContent: slot.status === 'missing' ? `${text} (missing)` : text }));
    const x = el('button', { type: 'button', className: 'link', textContent: ' ×', title: 'clear' });
    x.addEventListener('click', (e) => {
      e.stopPropagation();
      page.slots[key] = null;
      renderSlots();
    });
    label.append(x);
  }
  renderChips();
}

function fillSlot(key, file) {
  if (EXT_KIND[extOf(file.name)] !== 'picture') {
    page.slots[key] = { id: '', name: file.name, status: 'error', error: 'needs a picture' };
    renderSlots();
    return;
  }
  const slot = { id: '', name: file.name, status: 'uploading', error: '' };
  page.slots[key] = slot;
  upload(file).then((r) => { slot.id = r.id; slot.status = 'ready'; },
                    (e) => { slot.status = 'error'; slot.error = e.message; }).finally(renderSlots);
  renderSlots();
}

// ---------- prompt templates ----------
// Video shapes follow MiniMax's prompt guides (VIDEO_PROMPT_WRITING_GUIDE_{base,ref}_en.md): FL2VA checkpoints take
// the three-section base prompt, with an alignment line when frames are pinned; Ref2VA checkpoints take the six
// sections, whose summary prefix names the task. The guides cover video only, so the still templates are ours.

const FPS = 24;  // output frame rate; a pinned last frame sits at (frames - 1) / FPS seconds

function family(checkpoint) {
  if (/image/i.test(checkpoint)) return 'image';
  return /fl2va/i.test(checkpoint) ? 'base' : 'ref';
}

function refsOf(kind) { return tagged().filter((c) => c.kind === kind).map(chipTag); }

function lastMark() { return (Math.max(1, (parseInt($('frames').value, 10) || 1) - 1) / FPS).toFixed(2); }

const SOUND = ['overall_soundscape: [1-4 sentences of ambient and physical sound; no dialogue, no music]', '',
               'non_diegetic_music: [instruments, tempo and dynamics, or N/A]', ''];

function baseBody(shots) { return ['integrated_multimodal_description:', ...shots, '', ...SOUND]; }

// One subject per picture chip, or a placeholder subject when there are none.
function subjects(retention) {
  const pics = refsOf('picture');
  if (!pics.length) return { defs: ['<Subject 1>: [who or what, described in words]'], kept: [] };
  return {
    defs: pics.map((p, i) => `<Subject ${i + 1}>: [who or what] from ${p}, keeping [face, hair, clothing, colours].`),
    kept: pics.map((p, i) => `<Subject ${i + 1}>: [identity and look] ${retention} from ${p}.`),
  };
}

function refPrompt({ prefix, lead = '', defs, kept, shots }) {
  return [
    'subject_definitions:', ...defs, '',
    'summary:', `[${prefix}] ${lead}[one paragraph: who does what, where, in which style]`, '',
    'retention_analysis:', ...(kept.length ? kept : ['[one line per reference: what is kept and how]']), '',
    'detailed_description:', '[one or two sentences of overall style: live-action, cinematic, 2D-animated...]', ...shots, '',
    ...SOUND,
  ].join('\n');
}

const SHOT = '[Shot 1] [setting and lighting], [camera move in plain words, e.g. a slow push in], [the action as it unfolds].';
const SPEECH = '(S1), [age, voice timbre and pace], says: <d>[English] [the exact words]</d>';

const TEMPLATES = [
  // ----- Ref2VA (references) -----
  { id: 'ref-gen', group: 'video', family: 'ref', label: 'reference generation: subject in a new scene', build() {
    const s = subjects('fully_preserved');
    return refPrompt({ prefix: 'reference generation', ...s, shots: [SHOT.replace('[Shot 1] ', '[Shot 1] <Subject 1> ')] });
  } },
  { id: 'ref-swap', group: 'video', family: 'ref', label: 'character swap in a video', build() {
    const s = subjects('fully_preserved');
    const vid = refsOf('video')[0] || '<Video 1>';
    return refPrompt({
      prefix: 'video editing', lead: `The target video is an edited version of ${vid}. `, defs: s.defs,
      kept: [...s.kept, `${vid}: camera, motion, timing and scene partially_preserved; the person is replaced by <Subject 1>.`],
      shots: [`[Shot 1] [describe the shot of ${vid} with <Subject 1> in place of the original person, keeping the same moves].`],
    });
  } },
  { id: 'ref-multi', group: 'video', family: 'ref', label: 'multi-reference: several subjects together', build() {
    const s = subjects('fully_preserved');
    return refPrompt({ prefix: 'reference generation', ...s, shots: [
      '[Shot 1] [setting and lighting]. <Subject 1> [action]; <Subject 2> [action]; [how they interact, camera move].'] });
  } },
  { id: 'ref-i2v', group: 'video', family: 'ref', label: 'animate a picture (first frame)', build() {
    const pic = refsOf('picture')[0] || '<Picture 1>';
    return refPrompt({
      prefix: 'keyframe completion', lead: `The video starts exactly on ${pic}. `,
      defs: [`${pic}: the first frame of [Shot 1].`],
      kept: [`${pic}: fully_preserved at 0.00 seconds; style, subjects, clothing and layout stay consistent.`],
      shots: ['[Shot 1] Starting from the picture, [the first motion], then [how it develops], ending with [the result or reaction].'],
    });
  } },
  { id: 'ref-continue', group: 'video', family: 'ref', label: 'continue a video', build() {
    const vid = refsOf('video')[0] || '<Video 1>';
    return refPrompt({
      prefix: 'video continuation', lead: `The video picks up where ${vid} ends. `,
      defs: [`${vid}: the source video to continue.`],
      kept: [`${vid}: subjects, scene, style and lighting fully_preserved; the action carries on.`],
      shots: ['[Shot 1] [what happens next, continuing the last motion of the source], [camera move].'],
    });
  } },
  { id: 'ref-speech', group: 'video', family: 'ref', label: 'talking head with the voice from audio', build() {
    const s = subjects('fully_preserved');
    const aud = refsOf('audio')[0] || '<Audio 1>';
    return refPrompt({
      prefix: 'reference generation + audio reuse', defs: s.defs,
      kept: [...s.kept, `${aud}: fully_copy as the speech track of <Subject 1>.`],
      shots: [`[Shot 1] [framing, e.g. a static medium close-up]. <Subject 1> ${SPEECH}`],
    });
  } },
  { id: 'ref-shots', group: 'video', family: 'ref', label: 'multi-shot sequence', build() {
    const s = subjects('fully_preserved');
    return refPrompt({ prefix: 'reference generation', ...s, shots: [
      '[Shot 1] [opening shot: setting, <Subject 1>, action, camera].',
      '[Shot 2] At 00:03.000, the camera cuts to [the next angle and action].',
      '[Shot 3] At 00:06.000, the camera cuts to [the closing shot].'] });
  } },
  // ----- FL2VA (base) -----
  { id: 'base-t2v', group: 'video', family: 'base', label: 'text to video', build() {
    return baseBody([SHOT.replace('[Shot 1] ', '[Shot 1] [Style word: Cinematic / live-action / 2D-animated]. ')]).join('\n');
  } },
  { id: 'base-speech', group: 'video', family: 'base', label: 'text to video with dialogue', build() {
    return baseBody([`[Shot 1] [Style]. [Setting and framing]. [Who is on screen]. ${SPEECH}`,
                     '(S2), [voice], replies: <d>[English] [the exact words]</d>']).join('\n');
  } },
  { id: 'base-i2v', group: 'video', family: 'base', label: 'first frame to video', build() {
    return ['For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.', '',
            ...baseBody(['[Shot 1] [What the first frame shows], then [the action begins], [how it develops], ending with [the result].'])].join('\n');
  } },
  { id: 'base-fl', group: 'video', family: 'base', label: 'first and last frame', build() {
    return [`How the reference pictures align with the target video - Picture 1 (from Shot 1) aligns with the 0.00-second mark; Picture 2 (from Shot 1) aligns with the ${lastMark()}-second mark.`, '',
            ...baseBody(['[Shot 1] [The motion path from the first frame to the last: the visible changes in order, narrowing to the final pose]. Do not re-describe the two frames.'])].join('\n');
  } },
  { id: 'base-last', group: 'video', family: 'base', label: 'last frame (arrive at a picture)', build() {
    return [`How the reference pictures align with the target video - <Picture 1> (from [Shot 1]) aligns with the ${lastMark()}-second mark.`, '',
            ...baseBody(['[Shot 1] [A plausible opening state], [the action that leads there], gradually settling into [the final picture].'])].join('\n');
  } },
  { id: 'base-shots', group: 'video', family: 'base', label: 'multi-shot sequence', build() {
    return baseBody(['[Shot 1] [Style]. [opening shot: setting, subject, action, camera].',
                     '[Shot 2] At 00:03.000, the camera cuts to [the next angle and action].',
                     '[Shot 3] At 00:06.000, the shot transitions to [the closing shot].']).join('\n');
  } },
  // ----- stills: one descriptive paragraph, subject first -----
  { id: 'still-portrait', group: 'still', label: 'portrait', still: true, build() {
    const pic = refsOf('picture')[0];
    return `[Photo style, e.g. candid 35mm, editorial, studio] portrait of ${pic ? `the person from ${pic}` : '[who: age, look, hair, clothing]'}, [pose and expression], in [setting]. [Light: direction, quality, colour]. [Lens and framing, e.g. 85mm, head and shoulders, shallow depth of field]. [Colour grade and film or sensor look].`;
  } },
  { id: 'still-product', group: 'still', label: 'product shot', still: true, build() {
    const pic = refsOf('picture')[0];
    return `Commercial product photograph of ${pic ? `the product from ${pic}` : '[the product: material, colour, shape]'}, placed on [surface] against [background]. [Studio light setup: key, fill, rim, reflections]. [Camera angle and lens]. [Props and mood]. Crisp detail, accurate colour.`;
  } },
  { id: 'still-scene', group: 'still', label: 'landscape or scene', still: true, build() {
    return '[Style: photograph, matte painting, illustration] of [place] at [time of day and weather]. Foreground: [details]. Middle ground: [details]. Background: [details]. [Light and atmosphere]. [Camera: wide lens, eye level or aerial]. [Palette].';
  } },
  { id: 'still-refs', group: 'still', label: 'composite from references', still: true, build() {
    const pics = refsOf('picture');
    const who = pics.length ? pics.map((p, i) => `[subject ${i + 1}] from ${p}`).join(' and ') : '[subject] from <Picture 1>';
    return `[Photo style] image of ${who}, [what they are doing together] in [setting]. Keep [face, clothing, product details] exactly as in the references. [Light]. [Lens and framing]. [Colour grade].`;
  } },
];

function fillTemplates() {
  const fam = family($('checkpoint').value);
  const select = $('template');
  const keep = select.options[0];
  select.replaceChildren(keep);
  for (const [group, label] of [['video', 'video'], ['still', 'still image']]) {
    const items = TEMPLATES.filter((t) => t.group === group && (t.still ? true : t.family === fam));
    if (!items.length) continue;
    const og = el('optgroup', { label });
    for (const t of items) og.append(el('option', { value: t.id, textContent: t.label }));
    select.append(og);
  }
  select.value = '';
}

function insertTemplate() {
  const t = TEMPLATES.find((x) => x.id === $('template').value);
  $('template').value = '';
  if (!t) return;
  if (t.still) $('frames').value = 1;  // a still is a one-frame render
  else if ($('frames').value === '1') $('frames').value = 73;
  insertAtCaret(t.build() + '\n');
}

// ---------- settings ----------

function fillQuant(caps) {
  for (const part of QUANT_PARTS) {
    const select = $('q-' + part);
    select.replaceChildren(el('option', { value: '', textContent: 'auto' }));
    for (const c of caps.filter((x) => x.part === part)) {
      select.append(el('option', { value: c.value, textContent: c.value, disabled: !c.supported, title: c.reason || '' }));
    }
  }
}

function isPrequantized(name) { return /int4|nvfp4/i.test(name); }

function applyCheckpoint(name, preselect) {
  $('frame-slots').hidden = !/fl2va/i.test(name);
  fillTemplates();
  if (preselect) {  // the precision the CLI picks for a pre-quantized checkpoint
    const dit = /nvfp4/i.test(name) ? 'nvfp4' : /int4/i.test(name) ? 'w4a8' : '';
    const option = [...$('q-dit').options].find((o) => o.value === dit && !o.disabled);
    $('q-dit').value = option ? dit : '';
    if (isPrequantized(name))  // :fold is rejected on pre-quantized weights
      for (const row of document.querySelectorAll('.lora .mode')) if (row.value === 'fold') row.value = 'branch';
  }
  renderSlots();
}

function selectCheckpoint(name) {
  const select = $('checkpoint');
  if (name && ![...select.options].some((o) => o.value === name)) select.append(el('option', { value: name, textContent: name }));
  if (name) select.value = name;
}

function addLora(spec = {}) {
  const file = el('select', { className: 'file' });
  for (const name of new Set([...page.models.loras, ...(spec.file ? [spec.file] : [])]))
    file.append(el('option', { value: name, textContent: name }));
  if (spec.file) file.value = spec.file;
  const strength = el('input', { type: 'number', className: 'strength', step: '0.05', value: spec.strength ?? 1, title: 'strength' });
  const mode = el('select', { className: 'mode', title: 'fold bakes it into the weights (reload); branch and ref run it alongside' });
  for (const m of ['fold', 'branch', 'ref']) mode.append(el('option', { value: m, textContent: m }));
  mode.value = spec.mode || (isPrequantized($('checkpoint').value) ? 'branch' : 'fold');
  const x = el('button', { type: 'button', className: 'link', textContent: '×', title: 'remove' });
  const row = el('div', { className: 'lora' }, file, el('div', { className: 'opts' }, strength, mode), x);
  x.addEventListener('click', () => row.remove());
  $('loras').append(row);
}

// ---------- page state ----------

function collectState() {
  const slots = !$('frame-slots').hidden;
  const off = slotsUsed();
  const quant = {};
  for (const part of QUANT_PARTS) quant[part] = $('q-' + part).value;
  const advanced = {};
  for (const node of document.querySelectorAll('[data-opt]')) {
    const v = node.value.trim();
    if (v !== '') advanced[node.dataset.opt] = v;
  }
  const state = {
    prompt: $('prompt').value,
    prompt_neg: $('prompt-neg').value,
    refs: page.chips.filter((c) => c.status === 'ready' && !(off && c.kind !== 'audio'))
                    .map((c) => ({ id: c.id, kind: c.kind, size: c.size.trim() })),
    first_frame: slots && page.slots.first_frame?.status === 'ready' ? page.slots.first_frame.id : '',
    last_frame: slots && page.slots.last_frame?.status === 'ready' ? page.slots.last_frame.id : '',
    checkpoint: $('checkpoint').value,
    quant,
    loras: [...document.querySelectorAll('.lora')].map((row) => ({
      file: row.querySelector('.file').value,
      strength: Number(row.querySelector('.strength').value || 1),
      mode: row.querySelector('.mode').value,
    })).filter((l) => l.file),
    spark: { on: $('spark').checked, topk: Number($('spark-topk').value || 0.2), warmup: Number($('spark-warmup').value || 0.2) },
    size: $('size').value.trim(),
    frames: parseInt($('frames').value, 10) || 1,
    seed: parseInt($('seed').value, 10) || 0,
    steps: parseInt($('steps').value, 10) || 0,
    audio: $('audio').value,
    advanced,
  };
  const cfg = $('cfg').value.trim();
  if (cfg !== '') state.cfg = Number(cfg);
  return state;
}

function restore(entry) {
  const s = entry.state || {};
  const missing = new Set(entry.missing_refs || []);
  const asRef = (id) => ({ id, name: page.names[id] || id, status: missing.has(id) ? 'missing' : 'ready', error: '' });
  $('prompt').value = s.prompt || '';
  $('prompt-neg').value = s.prompt_neg || '';
  selectCheckpoint(s.checkpoint || '');
  for (const part of QUANT_PARTS) $('q-' + part).value = (s.quant && s.quant[part]) || '';
  $('loras').replaceChildren();
  for (const l of s.loras || []) addLora(l);
  const spark = s.spark || {};
  $('spark').checked = !!spark.on;
  $('spark-topk').value = spark.topk ?? 0.2;
  $('spark-warmup').value = spark.warmup ?? 0.2;
  $('size').value = s.size || '';
  $('frames').value = s.frames || 1;
  $('seed').value = s.seed ?? 0;
  $('steps').value = s.steps || 0;
  $('audio').value = s.audio || '';
  $('cfg').value = s.cfg ?? '';
  for (const node of document.querySelectorAll('[data-opt]')) node.value = (s.advanced && s.advanced[node.dataset.opt]) ?? '';
  page.chips = (s.refs || []).map((r) => ({ key: ++chipKey, kind: r.kind || 'picture', size: r.size || '', ...asRef(r.id) }));
  page.slots.first_frame = s.first_frame ? asRef(s.first_frame) : null;
  page.slots.last_frame = s.last_frame ? asRef(s.last_frame) : null;
  applyCheckpoint($('checkpoint').value, false);
  showError('');
  showOutput(entry.name);
}

// ---------- preview ----------

function showMedia(node) {
  const preview = $('preview');
  for (const child of [...preview.children]) if (child.id !== 'reloading') child.remove();
  preview.prepend(node);
}

function showOutput(name) {
  page.shown = name;
  $('out-name').textContent = '→ ' + name;
  showMedia(isImage(name) ? el('img', { src: outputUrl(name), alt: name })
                          : el('video', { src: outputUrl(name), controls: true, loop: true, preload: 'auto' }));
}

async function paintFrame() {
  const res = await fetch('/studio/frame', { cache: 'no-store' });
  if (res.status !== 200) return;
  const w = Number(res.headers.get('X-Frame-Width'));
  const h = Number(res.headers.get('X-Frame-Height'));
  const n = Number(res.headers.get('X-Frame-Count')) || 1;
  const rgb = new Uint8Array(await res.arrayBuffer());
  const width = w * n;  // the server lays the tiles out side by side in one RGB24 strip
  if (!w || !h || rgb.length < width * h * 3) return;
  const image = new ImageData(width, h);
  const rgba = image.data;
  for (let i = 0, j = 0; i < width * h * 3; i += 3, j += 4) {
    rgba[j] = rgb[i];
    rgba[j + 1] = rgb[i + 1];
    rgba[j + 2] = rgb[i + 2];
    rgba[j + 3] = 255;
  }
  let canvas = $('preview').querySelector('canvas');
  if (!canvas) {
    canvas = el('canvas');
    showMedia(canvas);
    page.shown = '';
  }
  canvas.width = width;
  canvas.height = h;
  canvas.getContext('2d').putImageData(image, 0, 0);
}

// ---------- live state ----------

function setBar(name, fraction, ms, running) {
  const bar = $('bar-' + name);
  bar.style.width = `${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%`;
  bar.classList.toggle('run', running);
  $('t-' + name).textContent = ms >= 0 ? seconds(ms) : running ? '...' : '--';
}

function updateHud(st) {
  // While an agent render holds the engine, the HUD shows its progress, labelled as the agent's.
  const is_agent = st.owner === 'agent';
  const phase = is_agent ? st.agent_phase || st.phase : st.phase;
  if (phase !== 'failed') page.phaseIndex = Math.max(0, ORDER.indexOf(phase));
  const at = ORDER[page.phaseIndex];
  const sampling = phase === 'sampling';
  setBar('encode', after(at, 'waiting') ? 1 : 0, st.encode_ms, phase === 'encoding');
  setBar('sample', after(at, 'sampling') ? 1 : sampling && st.steps ? st.step / st.steps : 0, st.dit_ms, sampling);
  setBar('decode', after(at, 'sampling') ? 1 : 0, st.decode_ms, phase === 'decoding');

  if (sampling && st.step > 0) {
    if (!page.stepMark || st.step < page.stepMark.step) page.stepMark = { step: st.step, t: performance.now(), rate: 0 };
    else if (st.step > page.stepMark.step) page.stepMark.rate = (performance.now() - page.stepMark.t) / (st.step - page.stepMark.step) / 1000;
  }
  const rate = st.dit_ms >= 0 && st.steps && !sampling ? st.dit_ms / st.steps / 1000 : page.stepMark?.rate || 0;
  const parts = [];
  if (rate > 0) parts.push(`${rate.toFixed(1)} s/step`);
  if (st.spark) parts.push(`spark ${Math.round(st.spark_topk * 100)} %`);
  if (st.quant) parts.push(st.quant);
  $('hud-rate').textContent = parts.length ? '\u00b7 ' + parts.join(' \u00b7 ') : '';
  const text = sampling ? `step ${st.step} / ${st.steps}` : phase === 'done' && st.steps ? `done \u00b7 ${st.steps} steps` : phase;
  $('hud-step').textContent = is_agent ? `agent job \u00b7 ${text}` : st.phase === 'waiting' ? 'waiting for agent job' : text;
}

function updateMemory(st) {
  const v = st.vram || {};
  const total = v.total_mb || 0;
  const pct = (mb) => (total ? `${Math.min(100, (mb / total) * 100).toFixed(1)}%` : '0');
  const held = v.held_mb || 0, other = v.other_mb || 0;
  // "now" is live; the engine keeps its weights loaded between renders, so it does not drop to 0 after one.
  $('mem-held').style.width = pct(held);
  $('mem-other').style.width = pct(other);
  $('mem-held').title = `this engine: ${gb(held)} GB`;
  $('mem-other').title = `other processes: ${gb(other)} GB`;
  $('mem-engine').textContent = total ? `${gb(held)} GB` : '--';
  $('mem-other-gb').textContent = total ? `${gb(other)} GB` : '--';
  $('mem-free').textContent = total ? `${gb(Math.max(0, total - (v.used_mb || 0)))} / ${gb(total)} GB` : '--';
  // The render box follows the running render live, then keeps that render's figures until the next one.
  const running = Boolean(st.owner) || BUSY.has(st.phase);
  $('mem-run').textContent = running ? 'this render' : 'last render';
  $('mem-run').parentNode.classList.toggle('live', running);
  $('mem-blocks').textContent = st.total_blocks ? `${st.resident_blocks}/${st.total_blocks} resident` : '--';
  $('mem-peak').textContent = st.peak_mb ? `${gb(st.peak_mb)} GB` : '--';
  $('mem-stream').hidden = !st.streaming;
}

function updateRender() {
  const button = $('render');
  const busy = BUSY.has(page.phase) || page.posting;
  const refs = [...page.chips, ...Object.values(page.slots).filter(Boolean)];
  const missing = refs.some((r) => r.status === 'missing');
  const uploading = refs.some((r) => r.status === 'uploading');
  button.disabled = busy || missing || uploading;
  button.textContent = page.phase === 'waiting' ? 'waiting for agent job'
    : busy ? (page.pending || page.posting ? 'rendering...' : 'engine busy')
    : missing ? 'missing reference' : uploading ? 'uploading...' : 'Render ▸';
}

function applyState(st) {
  const first = page.frameSeq < 0;
  const out = baseName(st.output);
  page.phase = st.phase;
  if (first) {
    page.frameSeq = BUSY.has(st.phase) ? 0 : st.frame_seq;  // reattach: paint the running render's newest frame
    if (BUSY.has(st.phase)) page.pending = out;
    else if (st.phase === 'done' && out) showOutput(out);
  }
  $('reloading').hidden = !st.reloading;
  $('engine-line').textContent = [st.gpu_name || page.caps?.gpu, st.quant].filter(Boolean).join(' · ');
  updateHud(st);
  updateMemory(st);
  if (BUSY.has(st.phase) && out) $('out-name').textContent = '→ ' + out;
  if (page.pending && out === page.pending) {
    if (st.phase === 'done') {
      page.pending = '';
      showOutput(out);
      loadHistory();
    } else if (st.phase === 'failed') {
      page.pending = '';
      showError(st.error || 'render failed');
    }
  }
  updateRender();
}

async function poll() {
  if (page.polling) return;
  page.polling = true;
  try {
    const st = await getJson('/studio/state');
    applyState(st);
    if (st.frame_seq && st.frame_seq !== page.frameSeq) {
      page.frameSeq = st.frame_seq;
      if (BUSY.has(st.phase)) await paintFrame();
    }
  } catch {
    $('engine-line').textContent = 'engine unreachable';
  } finally {
    page.polling = false;
  }
}

async function render() {
  showError('');
  page.posting = true;
  updateRender();
  try {
    const res = await fetch('/studio/render', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(collectState()),
    });
    const body = await res.json().catch(() => null);
    if (res.status !== 202) throw new Error(errorText(body, res.status));
    page.pending = body.output;
    page.phase = 'starting';
    page.stepMark = null;
    $('out-name').textContent = '→ ' + body.output;
  } catch (e) {
    showError(e.message);
  } finally {
    page.posting = false;
    updateRender();
  }
}

// ---------- history ----------

async function loadHistory() {
  let list;
  try { list = await getJson('/studio/history'); } catch { return; }
  const strip = $('history');
  strip.replaceChildren();
  if (!list.length) strip.append(el('span', { className: 'dim', textContent: 'no studio renders yet' }));
  for (const entry of list) {
    const src = outputUrl(entry.thumb_frame || entry.name);
    const media = isImage(entry.name) ? el('img', { src, alt: entry.name, loading: 'lazy' })
                                      : el('video', { src, muted: true, preload: 'metadata' });
    const x = el('button', { type: 'button', className: 'link x', textContent: '×', title: 'delete the output and its sidecar' });
    const missing = (entry.missing_refs || []).length;
    const thumb = el('div', { className: 'thumb', title: entry.name + (missing ? ` (${missing} reference(s) missing)` : '') },
                     media, el('div', { className: 'name', textContent: entry.name }), x);
    thumb.addEventListener('click', () => restore(entry));
    x.addEventListener('click', async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete ${entry.name} and its sidecar? Uploaded references are kept.`)) return;
      const res = await fetch('/studio/history/' + encodeURIComponent(entry.name), { method: 'DELETE' });
      if (!res.ok) showError(errorText(await res.json().catch(() => null), res.status));
      loadHistory();
    });
    strip.append(thumb);
  }
}

// ---------- wiring ----------

function wireDrop(node, onFiles) {
  node.addEventListener('dragover', (e) => { e.preventDefault(); e.stopPropagation(); node.classList.add('over'); });
  node.addEventListener('dragleave', () => node.classList.remove('over'));
  node.addEventListener('drop', (e) => {
    e.preventDefault();
    e.stopPropagation();
    node.classList.remove('over');
    if (e.dataTransfer.files.length) onFiles(e.dataTransfer.files);
  });
}

function wire() {
  for (const type of ['dragover', 'drop']) window.addEventListener(type, (e) => e.preventDefault());  // a stray drop must not navigate away
  wireDrop($('refs'), addFiles);
  $('ref-file').addEventListener('change', (e) => { addFiles(e.target.files); e.target.value = ''; });
  for (const key of ['first_frame', 'last_frame']) {
    const node = $(key.replace('_', '-'));
    wireDrop(node, (files) => fillSlot(key, files[0]));
    node.addEventListener('click', () => { slotTarget = key; $('slot-file').click(); });
  }
  $('slot-file').addEventListener('change', (e) => {
    if (e.target.files.length) fillSlot(slotTarget, e.target.files[0]);
    e.target.value = '';
  });
  $('checkpoint').addEventListener('change', () => applyCheckpoint($('checkpoint').value, true));
  $('add-lora').addEventListener('click', () => addLora());
  $('template').addEventListener('change', insertTemplate);
  $('reseed').addEventListener('click', () => { $('seed').value = Math.floor(Math.random() * 2 ** 31); });
  $('render').addEventListener('click', render);
}

async function init() {
  wire();
  $('seed').value = Math.floor(Math.random() * 2 ** 31);
  const [caps, models] = await Promise.all([
    getJson('/studio/caps').catch(() => ({})),
    getJson('/studio/models').catch(() => ({ checkpoints: [], loras: [] })),
    loadHistory(),
  ]);
  page.caps = caps;
  page.models = { checkpoints: models.checkpoints || [], loras: models.loras || [] };
  if (caps.gpu) { $('gpu').textContent = caps.gpu; $('gpu').title = caps.gpu; }
  if (caps.vram_total_mb) $('vram').textContent = `${gb(caps.vram_total_mb)} GB`;
  const arch = caps.arch || (caps.cc ? `sm_${caps.cc}` : '');
  if (arch) $('arch').textContent = arch;
  fillQuant(caps.caps || []);
  for (const name of page.models.checkpoints) $('checkpoint').append(el('option', { value: name, textContent: name }));
  selectCheckpoint(caps.active_checkpoint || page.models.checkpoints[0] || '');
  applyCheckpoint($('checkpoint').value, true);
  await poll();
  setInterval(poll, 250);
}

init();

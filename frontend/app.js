const $ = (id) => document.getElementById(id);
const video = $('flight');
const fields = [
  ['Horizontal position', 'Position relative to the center of the landing pad.'],
  ['Height', 'Vertical position relative to the landing pad.'],
  ['Horizontal speed', 'Sideways velocity; negative means moving left.'],
  ['Vertical speed', 'Vertical velocity; negative means descending.'],
  ['Tilt', 'Angle in radians; zero is upright.'],
  ['Spin', 'Angular velocity in environment observation units.'],
  ['Left leg contact', 'One means the left leg is touching the ground.'],
  ['Right leg contact', 'One means the right leg is touching the ground.'],
];
const scales = [1, 1.5, 1, 1, 1, 1, 1, 1];
let manifest, samples = [], selected = 0, loadId = 0, ready = false;
let chartMode = 'evaluation';
const signed = (value, digits = 2) => `${value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;

fields.forEach(([label, description], index) => {
  const item = document.createElement('div');
  item.className = 'observation';
  item.innerHTML = `<div class="obs-top"><label for="obs-${index}" title="${description}">${label}</label><output id="obs-${index}">—</output></div><div class="obs-track ${index > 5 ? 'contact' : ''}"><i id="bar-${index}" style="width:0%"></i></div>`;
  $('observations').append(item);
});

function notice(message, error = false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
  $('notice').hidden = !message;
}

function playbackState() {
  $('play').textContent = video.paused ? '▶ Play' : 'Ⅱ Pause';
  $('play').setAttribute('aria-label', video.paused ? 'Play flight' : 'Pause flight');
  $('play-state').textContent = !ready ? 'LOADING' : video.ended ? 'COMPLETE' : video.paused ? 'PAUSED' : 'REPLAYING';
  $('ended').hidden = !video.ended;
}

function sync() {
  if (!ready || !samples.length) return;
  const frame = Math.min(samples.length - 1, Math.max(0, Math.floor(video.currentTime * manifest.fps + 0.001)));
  const sample = samples[frame];
  $('current-reward').textContent = signed(sample.total);
  $('frame-count').textContent = `FRAME ${String(frame).padStart(4, '0')}`;
  $('timeline').value = frame;
  $('time-label').textContent = `${clock(video.currentTime)} / ${clock(video.duration || samples.length / manifest.fps)}`;
  sample.obs.forEach((value, index) => {
    $(`obs-${index}`).textContent = index > 5 ? value ? 'CONTACT' : 'NO CONTACT' : signed(value, 3);
    $(`bar-${index}`).style.width = `${Math.min(100, Math.abs(value) / scales[index] * 100)}%`;
  });
  document.querySelectorAll('[data-action]').forEach((element) => element.classList.toggle('selected', Number(element.dataset.action) === sample.action));
  $('action-code').textContent = sample.action === null ? 'AWAITING FIRST STEP' : `ACTION ${sample.action} / 0–3`;
}

async function loadEpisode(index, autoplay = false) {
  const request = ++loadId;
  ready = false;
  video.pause();
  ['play', 'reset', 'next', 'timeline'].forEach(id => $(id).disabled = true);
  $('ended').hidden = true;
  playbackState();
  const episode = manifest.episodes[index];
  notice(`Loading episode ${episode.id}…`);
  try {
    const response = await fetch(episode.telemetry);
    if (!response.ok) throw new Error('Telemetry is unavailable');
    const data = await response.json();
    if (request !== loadId) return;
    if (!Array.isArray(data) || data.length !== episode.steps + 1) throw new Error('Flight data is incomplete');
    selected = index;
    samples = data;
    video.poster = episode.poster;
    video.src = episode.video;
    video.load();
    video.playbackRate = Number($('speed').value);
    $('timeline').max = samples.length - 1;
    $('timeline').value = 0;
    $('flight-tag').textContent = `EPISODE ${String(episode.id).padStart(2, '0')} / ${manifest.episodes.length}`;
    $('outcome').textContent = episode.outcome;
    document.querySelectorAll('#episodes tr').forEach((row, rowIndex) => {
      row.classList.toggle('active', rowIndex === selected);
      row.querySelector('button').setAttribute('aria-current', rowIndex === selected ? 'true' : 'false');
    });
    ready = true;
    ['play', 'reset', 'next', 'timeline'].forEach(id => $(id).disabled = false);
    notice('');
    playbackState();
    sync();
    if (chartMode === 'evaluation') drawChart();
    if (autoplay) await play();
  } catch (error) {
    if (request !== loadId) return;
    ready = false;
    notice(`Could not load this flight. Select another episode or reload the page. (${error.message})`, true);
  }
}

async function play() {
  if (!ready) return;
  if (video.ended) video.currentTime = 0;
  try { await video.play(); }
  catch { notice('Playback could not start. Press Play again, or select another flight.', true); }
}

$('play').addEventListener('click', () => video.paused ? play() : video.pause());
$('reset').addEventListener('click', () => { video.pause(); video.currentTime = 0; $('ended').hidden = true; sync(); playbackState(); });
$('next').addEventListener('click', () => loadEpisode((selected + 1) % manifest.episodes.length, !video.paused));
$('speed').addEventListener('change', () => { video.playbackRate = Number($('speed').value); });
$('timeline').addEventListener('input', () => { video.currentTime = Number($('timeline').value) / manifest.fps; $('ended').hidden = true; sync(); });
['play', 'pause', 'ended', 'loadedmetadata', 'seeked'].forEach(event => video.addEventListener(event, () => { playbackState(); sync(); }));
video.addEventListener('error', () => { if (ready) notice('The flight video could not load. Check that the exported MP4 files were included in your deployment.', true); });
function tick() { if (!video.paused) sync(); requestAnimationFrame(tick); }
requestAnimationFrame(tick);

function renderLog() {
  $('episode-count').textContent = `${manifest.episodes.length} RECORDED`;
  manifest.episodes.forEach((episode, index) => {
    const row = document.createElement('tr');
    const id = document.createElement('td');
    const button = document.createElement('button');
    button.className = 'episode-link';
    button.textContent = `▶ ${String(episode.id).padStart(2, '0')}`;
    button.setAttribute('aria-label', `Watch episode ${episode.id}, ${episode.outcome}, reward ${episode.reward.toFixed(2)}`);
    button.addEventListener('click', () => loadEpisode(index, false));
    id.append(button);
    row.append(id);
    for (const value of [signed(episode.reward), episode.steps]) {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    }
    const outcome = document.createElement('td');
    const badge = document.createElement('span');
    badge.className = `outcome ${episode.outcome === 'Landed' ? 'landed' : episode.outcome === 'Crashed' ? 'crashed' : ''}`;
    badge.textContent = episode.outcome;
    outcome.append(badge); row.append(outcome); $('episodes').append(row);
  });
}

function svgElement(name, attributes = {}, text) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
  if (text !== undefined) element.textContent = text;
  return element;
}

function drawChart() {
  const chart = $('chart');
  chart.replaceChildren();
  const training = chartMode === 'training';
  const points = training ? manifest.training.map(item => [item.step, item.reward]) : manifest.episodes.map(item => [item.id, item.reward]);
  chart.append(svgElement('title', {id:'chart-accessible-title'}, training ? 'Training reward history' : 'Evaluation rewards'));
  chart.append(svgElement('desc', {id:'chart-accessible-description'}, training ? 'Mean reward over recent training episodes, plotted against training steps.' : `Scores from ${points.length} recorded flights. Average ${manifest.evaluation.mean}, target 200. Individual scores are available in the flight log.`));
  $('evaluation-tab').setAttribute('aria-pressed', String(!training));
  $('training-tab').setAttribute('aria-pressed', String(training));
  $('legend-text').textContent = training ? 'Training mean reward' : 'Original reward';
  if (!points.length) { chart.append(svgElement('text', {x:340, y:125, 'text-anchor':'middle', fill:'#70716d', 'font-size':15}, 'No training history was exported.')); return; }
  const left=48, right=660, top=16, bottom=205;
  const min=Math.floor(Math.min(0, ...points.map(p=>p[1]))/50)*50;
  const max=Math.ceil(Math.max(250, ...points.map(p=>p[1]))/50)*50;
  const first=training ? 0 : 1, last=Math.max(first+1, points.at(-1)[0]);
  const x=(value)=>left+(value-first)/(last-first)*(right-left);
  const y=(value)=>bottom-(value-min)/(max-min)*(bottom-top);
  for (let i=0;i<=4;i++) {
    const value=min+(max-min)*i/4;
    chart.append(svgElement('line',{x1:left,x2:right,y1:y(value),y2:y(value),stroke:'#e8e7e1','stroke-dasharray':'3 4'}));
    chart.append(svgElement('text',{x:left-10,y:y(value)+4,'text-anchor':'end',fill:'#7d7d76','font-size':11,'font-family':'monospace'}, Math.round(value)));
  }
  chart.append(svgElement('line',{x1:left,x2:right,y1:y(200),y2:y(200),stroke:'#8a977e','stroke-dasharray':'6 4'}));
  const path=points.map(([px,py],i)=>`${i?'L':'M'}${x(px).toFixed(2)},${y(py).toFixed(2)}`).join(' ');
  chart.append(svgElement('path',{d:`${path} L${x(points.at(-1)[0])},${bottom} L${x(points[0][0])},${bottom} Z`,fill:training?'#e8e1f5':'#fff3c8',opacity:'.6'}));
  chart.append(svgElement('path',{d:path,fill:'none',stroke:training?'#9273be':'#373b38','stroke-width':2,'stroke-linejoin':'round'}));
  if (!training) points.forEach(([px,py],index)=>{
    const dot=svgElement('circle',{cx:x(px),cy:y(py),r:index===selected?5.5:3.5,fill:index===selected?'#ffdc62':py>=200?'#9dcdb4':'#d9b0a0',stroke:'#333b37','stroke-width':1.3});
    dot.append(svgElement('title',{},`Episode ${px}: ${py.toFixed(2)} points`));
    chart.append(dot);
  });
  for (let i=0;i<=4;i++) {
    const value=first+(last-first)*i/4;
    chart.append(svgElement('text',{x:x(value),y:228,'text-anchor':'middle',fill:'#7d7d76','font-size':11,'font-family':'monospace'},training?`${Math.round(value/1000)}k`:`#${Math.round(value)}`));
  }
}
$('evaluation-tab').addEventListener('click',()=>{chartMode='evaluation';if(manifest)drawChart();});
$('training-tab').addEventListener('click',()=>{chartMode='training';if(manifest)drawChart();});

async function init() {
  try {
    const response = await fetch('data/manifest.json');
    if (!response.ok) throw new Error('Missing flight manifest');
    manifest = await response.json();
    if (manifest.schema !== 1 || !manifest.episodes?.length) throw new Error('No supported recordings found');
    $('mean').textContent = signed(manifest.evaluation.mean);
    $('mean-note').textContent = `± ${manifest.evaluation.std.toFixed(2)} · ${manifest.evaluation.count} evaluation flights`;
    $('rate').textContent = `${manifest.evaluation.solvedRate}%`;
    $('rate-note').textContent = 'Original reward ≥ 200';
    $('steps').textContent = manifest.model.trainingSteps ? `${(manifest.model.trainingSteps / 1_000_000).toFixed(1)}M` : '—';
    renderLog();
    drawChart();
    await loadEpisode(0);
  } catch (error) {
    notice(`The recordings could not be loaded. Serve the frontend over HTTP and include its data folder. (${error.message})`, true);
  }
}
init();

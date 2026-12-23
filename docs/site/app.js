// Notes of the three example lines as mula read them: [start in quarters, place 0..1, MIDI pitches, length]
const LINES = [{"length":10.0,"notes":[[0.0,0.1713,[67,62],0.5],[0.5,0.2076,[67,62],0.5],[1.0,0.2439,[67,62],0.5],[1.5,0.2802,[67,62],0.5],[2.0,0.3165,[67],0.5],[2.5,0.3882,[67,62],1.0],[3.5,0.4427,[67,62],0.5],[4.0,0.479,[67,62],0.5],[4.5,0.5152,[67],0.5],[5.0,0.6159,[67,62],0.5],[5.5,0.6522,[67,62],0.5],[6.0,0.6885,[67,62],0.5],[6.5,0.7248,[67,62],0.5],[7.0,0.7611,[67],0.5],[7.5,0.8329,[67,62],1.0],[8.5,0.8873,[67,62],0.5],[9.0,0.9236,[67,62],0.5],[9.5,0.9599,[67],0.5]]},{"length":6.0,"notes":[[0.0,0.1741,[78,72],1.0],[1.0,0.2566,[74,69],0.5],[1.5,0.3116,[76,69],0.5],[2.0,0.3667,[72,69],0.5],[2.5,0.484,[69,62],1.5],[4.0,0.6611,[71,67],0.167],[4.1667,0.6901,[71,67],0.167],[4.3333,0.719,[71,67],0.167],[4.5,0.7555,[71,67],0.25],[4.75,0.7922,[74,67],0.25],[5.0,0.8289,[72,67],0.167],[5.1667,0.8578,[72,67],0.167],[5.3333,0.8867,[72,67],0.167],[5.5,0.9232,[72,67],0.25],[5.75,0.9599,[74,67],0.25]]},{"length":11.0,"notes":[[0.0,0.1585,[71,67],0.5],[0.5,0.1881,[71,67],0.5],[1.0,0.2177,[71,67],0.25],[1.25,0.2432,[74,67],0.25],[1.5,0.3085,[67,62],0.5],[2.0,0.3381,[67,62],0.5],[2.5,0.3678,[67,62],0.25],[2.75,0.3933,[67,62],0.25],[3.0,0.4963,[67,62],0.333],[3.3333,0.5218,[67,62],0.333],[3.6667,0.5472,[67,64],0.333],[4.0,0.5871,[67,65],1.0],[5.0,0.6316,[67,65],1.0],[6.0,0.676,[67,65],1.0],[7.0,0.7599,[67,66],0.333],[7.3333,0.8039,[67],0.333],[7.6667,0.8294,[67,66],0.333],[8.0,0.8734,[67,64],1.0],[9.0,0.9178,[67,64],1.0],[10.0,0.9623,[67,64],1.0]]}];
const BOOKS = [75,36,22,82,62,31,71,16,100,15,71,14,36,94,63,100,71,61,38,17,21,15,23,79,58,25,13,17,18,51,9,7,11,21,20,15,26,9,27,39,41,81,50,46,51,25,30,29,46,62,7,44,33,59,23,36,19,11,32,10,21,20,25,19,16,23,50,18,30,10,25,18,10,21,14,15,7,9,8,124,38,47,16,19,51,46,54,57,48,33,33,1,5,13,1]; // kuis in each of the 95 books

const TEMPO = 100; // quarters per minute
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (s, el = document) => el.querySelector(s);

/* --- the two strings ----------------------------------------------------------------------- */
const box = $("#strings"), art = $("svg", box), OPEN = [67, 62];
const strings = [0.27, 0.73].map((at, i) => {
  const ns = "http://www.w3.org/2000/svg";
  const blur = art.appendChild(document.createElementNS(ns, "path")), line = art.appendChild(document.createElementNS(ns, "path"));
  blur.setAttribute("fill", "#23297a");
  blur.setAttribute("opacity", ".2");
  line.setAttribute("fill", "none");
  line.setAttribute("stroke", "#23297a");
  line.setAttribute("stroke-width", i ? 4 : 2.5);
  return { at, line, blur, swing: 0, born: 0 };
});
let running = false;
function draw(now) {
  const w = box.clientWidth, h = box.clientHeight;
  let moving = false;
  for (const s of strings) {
    const age = (now - s.born) / 1000, a = s.swing * Math.exp(-age * 2.6), y = s.at * h;
    const live = a > 0.3, bend = live ? a * Math.cos(age * 88) : 0;
    s.line.setAttribute("d", `M0 ${y} Q${w / 2} ${y + 2 * bend} ${w} ${y}`);
    s.blur.setAttribute("d", live ? `M0 ${y} Q${w / 2} ${y - 2 * a} ${w} ${y} Q${w / 2} ${y + 2 * a} 0 ${y}` : "");
    moving ||= live;
  }
  running = moving;
  if (moving) requestAnimationFrame(draw);
}
function swing(i, force = 1) {
  if (calm) return;
  strings[i].swing = box.clientHeight * 0.15 * force;
  strings[i].born = performance.now();
  if (!running) { running = true; requestAnimationFrame(draw); }
}
addEventListener("resize", () => draw(performance.now()));
draw(0);

/* --- sound: a plucked string (Karplus-Strong) ---------------------------------------------- */
let audio, out;
const plucks = new Map();
function wake() {
  if (!audio) {
    audio = new (window.AudioContext || window.webkitAudioContext)();
    out = audio.createDynamicsCompressor();
    out.connect(audio.destination);
  }
  return audio.resume();
}
function pluck(midi) {
  if (plucks.has(midi)) return plucks.get(midi);
  const rate = audio.sampleRate, buffer = audio.createBuffer(1, rate * 1.6, rate), data = buffer.getChannelData(0);
  const period = rate / (440 * 2 ** ((midi - 69) / 12)), n = Math.floor(period - 0.5), part = period - 0.5 - n, loop = new Float32Array(n + 1);
  let low = 0;
  for (let i = 0; i <= n; i++) loop[i] = low = 0.45 * low + 0.55 * (Math.random() * 2 - 1);
  let k = 0;
  for (let i = 0; i < data.length; i++) {
    const a = loop[k], b = loop[(k + 1) % (n + 1)];
    data[i] = a * Math.min(1, (data.length - i) / 4000);
    loop[k] = 0.9945 * ((1 - 0.5 * (1 - part)) * a + 0.5 * (1 - part) * b);
    k = (k + 1) % (n + 1);
  }
  const made = { buffer, tune: (n + 0.5 + 0.5 * part) / period }; // the loop is a little short or long: corrected in playback
  plucks.set(midi, made);
  return made;
}
function sound(midi, when, gain = 0.5) {
  const s = audio.createBufferSource(), g = audio.createGain();
  const { buffer, tune } = pluck(midi);
  s.buffer = buffer;
  s.playbackRate.value = tune;
  g.gain.value = gain;
  s.connect(g).connect(out);
  s.start(when);
  return s;
}
for (const b of box.querySelectorAll("button")) {
  b.addEventListener("click", async () => {
    const i = +b.dataset.string;
    await wake();
    sound(OPEN[i], audio.currentTime);
    swing(i);
  });
}

/* --- the example lines ---------------------------------------------------------------------- */
const play = $("#play"), head = $("#head"), scroller = $("#scroller"), picks = [...document.querySelectorAll(".picker button")];
const label = $("span", play), icon = $("#playicon");
let chosen = 0, voices = [], timer = 0;
function stop() {
  cancelAnimationFrame(timer);
  voices.forEach((v) => { try { v.stop(); } catch { /* already over */ } });
  voices = [];
  timer = 0;
  head.hidden = true;
  label.textContent = "Тыңдау";
  icon.setAttribute("d", "M5 3l12 7-12 7z");
}
async function start() {
  await wake();
  const { notes, length } = LINES[chosen], beat = 60 / TEMPO, t0 = audio.currentTime + 0.12;
  for (const [at, , pitches] of notes) pitches.forEach((m, i) => voices.push(sound(m, t0 + at * beat + i * 0.012, 0.42)));
  label.textContent = "Тоқтату";
  icon.setAttribute("d", "M4 4h12v12H4z");
  let next = 0;
  const step = () => {
    const now = (audio.currentTime - t0) / beat;
    while (next < notes.length && notes[next][0] <= now) {
      const [, x, pitches] = notes[next++];
      head.hidden = false;
      head.style.left = x * 100 + "%";
      const line = $(".score"), over = line.offsetLeft + x * line.clientWidth - scroller.clientWidth * 0.55;
      if (scroller.scrollWidth > scroller.clientWidth) scroller.scrollTo({ left: over, behavior: calm ? "auto" : "smooth" });
      pitches.forEach((_, i) => swing(i, 0.8));
    }
    if (now > length + 0.6) return stop();
    timer = requestAnimationFrame(step);
  };
  timer = requestAnimationFrame(step);
}
play.addEventListener("click", () => (timer ? stop() : start()));
picks.forEach((b, i) => b.addEventListener("click", () => {
  stop();
  chosen = i;
  picks.forEach((p, k) => p.setAttribute("aria-pressed", k === i));
  $("#scan").removeAttribute("height");
  $("#scan").src = `site/scan-${i + 1}.png`;
  $("#read").src = `site/read-${i + 1}.svg`;
  scroller.scrollTo({ left: 0 });
}));

/* --- books and tests -------------------------------------------------------------------------- */
const most = Math.max(...BOOKS);
$("#shelf").innerHTML = BOOKS.map((n) => `<i style="height:${Math.max(1.5, (100 * n) / most)}%"></i>`).join("");
const TESTS = [
  { title: "Такт толық дұрыс оқылды", of: 82, wide: true, perRow: 41, rows: [["Бастапқы модель", 54], ["mula", 68]] },
  { title: "Баспадағы форшлаг табылды", of: 39, perRow: 20, rows: [["Бастапқы модель", 8], ["mula", 31]] },
  { title: "mula басқа белгілерді қалай оқиды", perRow: 25, rows: [["Триоль бар такт", 22, 25], ["Паузасы көп беттің тактісі", 39, 46], ["Қолжазба такт", 9, 29]], own: true },
];
$("#tests").innerHTML = TESTS.map((t) => `<div class="test${t.wide ? " wide" : ""}"><h3>${t.title}</h3>${t.rows.map(([who, n, of = t.of]) =>
  `<div class="row${who === "mula" || t.own ? " mula" : ""}"><p><span>${who}</span><span>${of} ішінен ${n}</span></p><div class="cells" aria-hidden="true" style="--n:${t.perRow};--few:${Math.min(t.perRow, 21)}">${
    Array.from({ length: of }, (_, i) => `<i${i < n ? ' class="on"' : ""}></i>`).join("")}</div></div>`).join("")}</div>`).join("");

/* --- copy buttons ----------------------------------------------------------------------------- */
for (const pre of document.querySelectorAll("pre")) {
  const b = document.createElement("button"), text = $("code", pre).textContent;
  b.type = "button";
  b.className = "copy";
  b.textContent = "Көшіру";
  b.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text); b.textContent = "Көшірілді"; } catch { b.textContent = "Көшірілмеді, қолмен белгілеңіз"; }
    setTimeout(() => (b.textContent = "Көшіру"), 1800);
  });
  const top = document.createElement("div"), title = pre.previousElementSibling;
  top.className = "step";
  title.replaceWith(top);
  top.append(title, b);
}

/* one silent strum when the page opens */
setTimeout(() => { swing(0); setTimeout(() => swing(1), 90); }, 500);

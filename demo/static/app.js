"use strict";
const T = {
  vi: {
    title: "Bàn duyệt phát âm", nav_review: "Duyệt", nav_add: "Thêm bài đọc", nav_class: "Cả lớp", other: "English",
    add_h: "Thêm bài đọc", add_hint: "Người học đọc đúng câu bên dưới. Bản ghi chỉ lưu trên máy này.", text: "Câu cần đọc",
    learner: "Tên hoặc mã người học", learner_hint: "Khi chọn nhiều tệp, để trống ô này thì tên tệp được dùng làm mã người học.",
    rec: "Ghi âm", stop: "Dừng và chấm", files: "Chọn tệp âm thanh", scoring: "đang chấm…", done: "xong, có {n} âm cần nghe lại", open: "Mở",
    empty: "Chưa có bài đọc nào.", pick: "Chọn một bài đọc để bắt đầu.", flags: "{n} âm cần nghe", rev_full: "đã nghe cả câu, {n} lỗi",
    rev_flagged: "đã nghe âm được tô, {n} lỗi", level: "Số âm được tô", lv_n: "Tô {n} âm đáng ngờ nhất", lv_all: "Tô mọi âm đáng ngờ", play_all: "Nghe cả câu", play_word: "Nghe từ", prev: "Âm trước", next: "Âm sau",
    none: "Máy không thấy âm nào đáng ngờ. Hãy nghe cả câu, và bấm vào âm nào nghe sai.", intro: "Âm tô vàng là âm máy nghi sai. Bấm vào một âm bất kỳ để nghe và ghi kết luận.",
    in_word: "Âm {p} trong từ “{w}”", guess: "Máy đoán nghe như {p}.", guess_del: "Máy đoán âm này bị bỏ.", not_flag: "Máy không nghi âm này.",
    ok: "Đúng", like: "Nghe như {p}", dropped: "Bị bỏ", other_ph: "Nghe như âm khác…", clear: "Xoá kết luận",
    save_full: "Lưu, tôi đã nghe cả câu", save_flag: "Lưu, chỉ nghe âm được tô",
    save_hint: "Chỉ những câu được nghe hết mới dùng để cập nhật tỉ lệ lỗi của lớp, vì lỗi máy bỏ sót chỉ lộ ra khi nghe cả câu.",
    undecided: "Còn {n} âm được tô chưa có kết luận.", saved: "Đã lưu.", del: "Xoá bài này", del2: "Bấm lần nữa để xoá hẳn", deleted: "Đã xoá bài đọc và bản ghi.",
    class_h: "Lỗi của cả lớp", class_empty: "Chưa có câu nào được nghe hết. Bảng này chỉ tính các câu đó.", phone: "Âm", err: "Lỗi / đã nghe", start: "Tỉ lệ ban đầu",
    now: "Tỉ lệ đang dùng", heard: "Thường nghe thành", words: "Từ hay sai", learners: "Từng người học", recs: "Số câu", main: "Âm hay sai", export: "Tải nhãn (CSV)",
    trust: "Trong {c} âm máy tô và thầy cô đã nghe, {a} âm là lỗi thật. Thầy cô tìm thêm {m} lỗi máy bỏ sót.", gone: "bỏ âm",
    keys: "Phím tắt: cách = nghe từ, 1 = đúng, 2 = như máy đoán, 3 = bị bỏ, ← → = chuyển âm.",
    e_no_words: "Chưa có câu cần đọc.", e_unknown_words: "Từ không có trong từ điển: {d}. Hãy viết số bằng chữ hoặc đổi từ.", e_text_too_long: "Câu dài quá 60 từ.",
    e_no_learner: "Hãy nhập tên hoặc mã người học.", e_bad_audio: "Không đọc được tệp âm thanh này.", e_audio_too_short: "Bản ghi quá ngắn.", e_audio_too_long: "Bản ghi dài quá 30 giây.",
    e_silent: "Bản ghi không có tiếng.", e_too_short_for_text: "Bản ghi quá ngắn so với câu.", e_file_too_large: "Tệp lớn quá 30 MB.", e_mic: "Trình duyệt không mở được micro.",
    e_server: "Có lỗi khi chấm. Hãy thử lại.", e_net: "Không kết nối được với chương trình. Hãy kiểm tra cửa sổ đang chạy nó."
  },
  en: {
    title: "Pronunciation review tool", nav_review: "Review", nav_add: "Add readings", nav_class: "Class", other: "Tiếng Việt",
    add_h: "Add readings", add_hint: "The learner reads the sentence below. Recordings stay on this computer.", text: "Sentence to read",
    learner: "Learner name or code", learner_hint: "With several files, leave this empty to use the file names as learner codes.",
    rec: "Record", stop: "Stop and score", files: "Choose audio files", scoring: "scoring…", done: "done, {n} phones to check", open: "Open",
    empty: "No readings yet.", pick: "Choose a reading to start.", flags: "{n} phones to check", rev_full: "whole sentence heard, {n} errors",
    rev_flagged: "flagged phones heard, {n} errors", level: "Phones to flag", lv_n: "Flag the {n} most suspicious", lv_all: "Flag every suspicious phone", play_all: "Play sentence", play_word: "Play word", prev: "Previous", next: "Next",
    none: "Nothing looks suspicious. Play the sentence and click any phone that sounds wrong.", intro: "Yellow phones may be wrong. Click any phone to hear it and record your decision.",
    in_word: "{p} in “{w}”", guess: "Machine guess: sounds like {p}.", guess_del: "Machine guess: this phone is missing.", not_flag: "The machine did not flag this phone.",
    ok: "Correct", like: "Sounds like {p}", dropped: "Missing", other_ph: "Sounds like another phone…", clear: "Clear decision",
    save_full: "Save, I heard the whole sentence", save_flag: "Save, flagged phones only",
    save_hint: "Only sentences heard in full update the class error rates, because errors the machine missed only show up there.",
    undecided: "{n} flagged phones still need a decision.", saved: "Saved.", del: "Delete reading", del2: "Click again to delete for good", deleted: "Reading and recording deleted.",
    class_h: "Errors in this class", class_empty: "No sentence has been heard in full yet. This table only counts those.", phone: "Phone", err: "Errors / heard", start: "Starting rate",
    now: "Rate in use", heard: "Often heard as", words: "Frequent words", learners: "Learners", recs: "Sentences", main: "Frequent errors", export: "Download labels (CSV)",
    trust: "Of {c} flagged phones you checked, {a} were real errors. You found {m} more that the machine missed.", gone: "missing",
    keys: "Keys: space = play word, 1 = correct, 2 = as guessed, 3 = missing, ← → = move between phones.",
    e_no_words: "Enter a sentence first.", e_unknown_words: "Not in the dictionary: {d}. Spell out numbers or change the word.", e_text_too_long: "The sentence has more than 60 words.",
    e_no_learner: "Enter a learner name or code.", e_bad_audio: "This audio file cannot be read.", e_audio_too_short: "The recording is too short.", e_audio_too_long: "The recording is longer than 30 seconds.",
    e_silent: "The recording is silent.", e_too_short_for_text: "The recording is too short for this sentence.", e_file_too_large: "The file is larger than 30 MB.", e_mic: "The browser could not open the microphone.",
    e_server: "Scoring failed. Please try again.", e_net: "The program is not responding. Check the window where it runs."
  }
};
const SAMPLES = ["I think both of these books are about the weather.", "She needs three glasses of milk for the breakfast table.", "My friends walked past the old church last night."];
const IPA = { AA: "ɑ", AE: "æ", AH: "ʌ", AO: "ɔ", AW: "aʊ", AY: "aɪ", B: "b", CH: "tʃ", D: "d", DH: "ð", EH: "ɛ", ER: "ɝ", EY: "eɪ", F: "f", G: "ɡ", HH: "h", IH: "ɪ", IY: "i", JH: "dʒ", K: "k", L: "l", M: "m", N: "n", NG: "ŋ", OW: "oʊ", OY: "ɔɪ", P: "p", R: "r", S: "s", SH: "ʃ", T: "t", TH: "θ", UH: "ʊ", UW: "u", V: "v", W: "w", Y: "j", Z: "z", ZH: "ʒ" };
const $ = s => document.querySelector(s);
const params = new URLSearchParams(location.search);
let limit = 3, lang = params.get("lang") === "en" ? "en" : "vi", view = "review", cur = null, labels = {}, sel = -1, ctx = null, buf = null, src = null, recorder = null;
const t = (k, v = {}) => (T[lang][k] ?? T[lang].e_server).replace(/\{(\w)\}/g, (_, x) => v[x] ?? "");
const ipa = p => "/" + (IPA[p] || p) + "/";

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "on") e.addEventListener("click", v);
    else if (k.includes("-") || k === "role" || k === "colspan") e.setAttribute(k, v);
    else e[k] = v;
  }
  e.append(...kids.filter(k => k !== null && k !== undefined));
  return e;
}
function note(msg, err) {
  const n = $("#note");
  n.textContent = msg; n.className = err ? "err" : ""; n.hidden = !msg;
}
async function api(path, opt) {
  let r;
  try { r = await fetch(path, opt); } catch { throw { code: "net" }; }
  const j = await r.json().catch(() => ({ error: "server" }));
  if (!r.ok) throw { code: j.error, d: j.detail };
  return j;
}
const fail = e => note(t("e_" + (e.code || "server"), { d: e.d }), true);

/* audio */
async function loadAudio(id) {
  ctx ??= new AudioContext();
  buf = null;
  const r = await fetch(`/api/recordings/${id}/audio`);
  if (r.ok) { const b = await ctx.decodeAudioData(await r.arrayBuffer()); if (cur && cur.id === id) buf = b; }
}
function play(a, b) {
  if (!buf) return;
  ctx.resume();
  if (src) src.stop();
  src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
  a = Math.max(0, a); src.start(0, a, Math.min(buf.duration, b) - a);
}
function playWord() {
  if (sel < 0) return play(0, buf ? buf.duration : 0);
  const w = cur.items.filter(p => p.word_index === cur.items[sel].word_index);
  play(w[0].start - .12, w[w.length - 1].end + .12);
}

/* review */
const isFlag = p => p.rank > 0 && p.rank <= limit;
const flagged = () => cur.items.map((p, i) => i).filter(i => isFlag(cur.items[i]));
async function loadQueue() {
  const list = await api("/api/recordings");
  const status = r => r.reviewed ? t("rev_" + r.reviewed, { n: r.errors }) : t("flags", { n: Math.min(r.flags, limit) });
  $("#queue").replaceChildren(...(list.length ? list.sort((a, b) => !!a.reviewed - !!b.reviewed || b.flags - a.flags).map(r =>
    el("button", { className: "item", "aria-current": String(!!cur && cur.id === r.id), on: () => openRec(r.id) },
      el("b", {}, r.learner), el("span", { title: r.text }, r.text), el("span", {}, status(r)))) :
    [el("p", { className: "hint" }, t("empty")), el("button", { className: "primary", on: () => show("add") }, t("nav_add"))]));
}
function seedLabels() {  // saved decisions; "correct" is only drawn on flagged phones
  cur.items.forEach((p, i) => { if (p.label && !labels[i] && (p.label !== "C" || isFlag(p))) labels[i] = { label: p.label, heard: p.heard }; });
}
function setRec(r) {
  cur = r; labels = {}; seedLabels();
  sel = flagged()[0] ?? -1;
}
async function openRec(id) {
  try {
    note(""); setRec(await api(`/api/recordings/${id}`));
    show("review"); loadAudio(id).catch(() => note(t("e_bad_audio"), true));
  } catch (e) { fail(e); }
}
function decide(label, heard) {
  if (sel < 0) return;
  if (label) labels[sel] = { label, heard: heard || "" }; else delete labels[sel];
  const f = flagged(), nxt = f.find(i => i > sel && !labels[i]) ?? f.find(i => !labels[i]);
  if (label && nxt !== undefined && isFlag(cur.items[sel])) sel = nxt;
  drawSheet();
}
function move(d) {
  const f = flagged(); if (!f.length) return;
  const k = f.indexOf(sel);
  sel = f[k < 0 ? 0 : (k + d + f.length) % f.length]; drawSheet(); playWord();
}
function drawSheet() {
  const box = $("#sheet");
  if (!cur) return box.replaceChildren(el("p", { className: "hint" }, t("pick")));
  const level = el("select", { "aria-label": t("level") }, ...[3, 5, 999].map(n => el("option", { value: n, selected: n === limit }, n > 99 ? t("lv_all") : t("lv_n", { n }))));
  level.addEventListener("change", () => { limit = +level.value; seedLabels(); if (sel < 0 || !isFlag(cur.items[sel])) sel = flagged()[0] ?? -1; drawSheet(); loadQueue().catch(fail); });
  const words = [];
  cur.items.forEach((p, i) => {
    if (!words.length || words[words.length - 1].k !== p.word_index) words.push({ k: p.word_index, w: p.word, ph: [] });
    const l = labels[i], heard = l && l.label === "S" ? IPA[l.heard] : l && l.label === "D" ? "∅" : "";
    words[words.length - 1].ph.push(el("button", {
      className: "ph " + (l ? l.label : isFlag(p) ? "flag" : ""), "aria-pressed": String(i === sel), "aria-label": `${p.word} ${ipa(p.phone)}`,
      on: () => { sel = i; drawSheet(); playWord(); }
    }, el("span", {}, IPA[p.phone] || p.phone), heard ? el("small", {}, "→ " + heard) : null));
  });
  const kids = [el("h2", {}, cur.learner), el("p", { className: "hint" }, flagged().length ? t("intro") : t("none")),
    el("div", { className: "row" }, el("button", { on: () => play(0, buf ? buf.duration : 0) }, "▶ " + t("play_all")), level),
    el("div", { className: "words" }, ...words.map(w => el("div", { className: "word" }, el("b", {}, w.w), el("div", { className: "phones" }, ...w.ph))))];
  if (sel >= 0) {
    const p = cur.items[sel], pick = el("select", { "aria-label": t("other_ph") }, el("option", { value: "" }, t("other_ph")),
      ...Object.keys(IPA).filter(x => x !== p.phone).map(x => el("option", { value: x }, ipa(x))));
    pick.addEventListener("change", () => pick.value && decide("S", pick.value));
    const like = p.guess && IPA[p.guess] && p.guess !== p.phone;
    kids.push(el("div", { className: "panel" },
      el("p", {}, el("b", {}, t("in_word", { p: ipa(p.phone), w: p.word }))),
      el("p", { className: "hint" }, isFlag(p) ? (like ? t("guess", { p: ipa(p.guess) }) : t("guess_del")) : t("not_flag")),
      el("div", { className: "row" }, el("button", { on: playWord }, "▶ " + t("play_word")), el("button", { on: () => decide("C") }, "✓ " + t("ok")),
        like ? el("button", { on: () => decide("S", p.guess) }, t("like", { p: ipa(p.guess) })) : null,
        el("button", { on: () => decide("D") }, t("dropped")), pick, labels[sel] ? el("button", { className: "quiet", on: () => decide(null) }, t("clear")) : null),
      el("p", { className: "hint" }, t("keys"))));
  }
  const del = el("button", { className: "quiet danger end", on: async () => {
    if (!del.dataset.sure) { del.dataset.sure = "1"; del.textContent = t("del2"); return; }
    try { await api(`/api/recordings/${cur.id}`, { method: "DELETE" }); cur = null; sel = -1; note(t("deleted")); show("review"); } catch (e) { fail(e); }
  } }, t("del"));
  kids.push(el("div", { className: "row" }, el("button", { className: "primary", on: () => save("full") }, t("save_full")),
    flagged().length ? el("button", { on: () => save("flagged") }, t("save_flag")) : null, del), el("p", { className: "hint" }, t("save_hint")));
  box.replaceChildren(...kids);
}
async function save(mode) {
  const left = flagged().filter(i => !labels[i]);
  if (left.length) { sel = left[0]; drawSheet(); return note(t("undecided", { n: left.length }), true); }
  try {
    setRec(await api(`/api/recordings/${cur.id}/review`, { method: "POST", body: JSON.stringify({ mode, labels, limit }) }));
    note(t("saved")); drawSheet(); await loadQueue();
  } catch (e) { fail(e); }
}

/* add */
async function submit(name, text, blob) {
  const li = el("li", {}, `${name || "?"}: ${t("scoring")}`);
  $("#jobs").prepend(li);
  try {
    const { id } = await api(`/api/recordings?${new URLSearchParams({ learner: name, text })}`, { method: "POST", body: blob });
    const r = await api(`/api/recordings/${id}`);
    li.replaceChildren(`${name}: ${t("done", { n: r.items.filter(isFlag).length })} `, el("button", { on: () => openRec(id) }, t("open")));
  } catch (e) { li.className = "err"; li.textContent = `${name || "?"}: ${t("e_" + (e.code || "server"), { d: e.d })}`; }
}
async function toggleRecord() {
  if (recorder) return recorder.stop();
  const name = $("#learner").value.trim(), text = $("#text").value.trim();
  if (!text) return note(t("e_no_words"), true);
  if (!name) return note(t("e_no_learner"), true);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const parts = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = e => parts.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach(x => x.stop());
      const type = recorder.mimeType; recorder = null; $("#rec").textContent = t("rec");
      submit(name, text, new Blob(parts, { type }));
    };
    recorder.start(); note(""); $("#rec").textContent = t("stop");
  } catch { recorder = null; note(t("e_mic"), true); }
}
async function chooseFiles(e) {
  const text = $("#text").value.trim(), one = $("#learner").value.trim(), files = [...e.target.files];
  e.target.value = "";
  if (!text) return note(t("e_no_words"), true);
  note("");
  for (const f of files) await submit(one || f.name.replace(/\.[^.]+$/, ""), text, f);
}

/* class */
async function drawClass() {
  const s = await api("/api/summary"), pct = x => Math.round(100 * x) + "%", name = h => h ? ipa(h) : t("gone");
  const table = (head, rows) => el("div", { className: "scroll" }, el("table", {}, el("thead", {}, el("tr", {}, ...head.map(([h, n]) => el("th", { className: n ? "n" : "" }, h)))),
    el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map((c, i) => el("td", { className: head[i][1] ? "n" : "" }, c)))))));
  const kids = [el("div", { className: "row" }, el("h2", {}, t("class_h")), el("a", { className: "button end", href: "/api/export.csv", download: "" }, t("export")))];
  if (s.checked) kids.push(el("p", {}, t("trust", { c: s.checked, a: s.agreed, m: s.missed })));
  if (!s.phones.length) kids.push(el("p", { className: "hint" }, t("class_empty")));
  else kids.push(table([[t("phone")], [t("err"), 1], [t("start"), 1], [t("now"), 1], [t("heard")], [t("words")]],
    s.phones.map(p => [ipa(p.phone), `${p.errors} / ${p.n}`, pct(p.start), pct(p.now), p.heard.map(([h, n]) => `${name(h)} ×${n}`).join(", "), p.words.map(w => w[0]).join(", ")])),
    el("h3", {}, t("learners")), table([[t("learner")], [t("recs"), 1], [t("err"), 1], [t("main")]],
      s.learners.map(a => [a.learner, String(a.recs), `${a.errors} / ${a.n}`, a.by.map(([p, n]) => `${ipa(p)} ×${n}`).join(", ")])));
  $("#class").replaceChildren(...kids);
}

/* shell */
async function show(v) {
  view = v;
  for (const s of ["review", "add", "class"]) $("#" + s).hidden = s !== v;
  document.querySelectorAll("nav button").forEach(b => b.dataset.view === v ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  try { if (v === "review") { drawSheet(); await loadQueue(); } if (v === "class") await drawClass(); } catch (e) { fail(e); }
}
function applyLang() {
  document.documentElement.lang = lang; document.title = t("title");
  document.querySelectorAll("[data-t]").forEach(e => { e.textContent = t(e.dataset.t); });
  $("#lang").textContent = t("other"); if (recorder) $("#rec").textContent = t("stop");
}
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll("nav button").forEach(b => b.addEventListener("click", () => { note(""); show(b.dataset.view); }));
  $("#lang").addEventListener("click", () => { lang = lang === "vi" ? "en" : "vi"; note(""); applyLang(); show(view); });
  $("#samples").append(...SAMPLES.map(s => el("button", { on: () => { $("#text").value = s; } }, s)));
  $("#rec").addEventListener("click", toggleRecord);
  $("#files").addEventListener("change", chooseFiles);
  document.addEventListener("keydown", e => {
    if (view !== "review" || !cur || e.metaKey || e.ctrlKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    const p = cur.items[sel];
    if (e.key === " ") { if (e.target.tagName === "BUTTON" && !e.target.classList.contains("ph")) return; e.preventDefault(); playWord(); }
    else if (e.key === "ArrowRight") move(1); else if (e.key === "ArrowLeft") move(-1);
    else if (e.key === "1") decide("C"); else if (e.key === "3") decide("D");
    else if (e.key === "2" && p) { if (p.guess && IPA[p.guess] && p.guess !== p.phone) decide("S", p.guess); else decide("D"); }
  });
  applyLang(); show("review");
});

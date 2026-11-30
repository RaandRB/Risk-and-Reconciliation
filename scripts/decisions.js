const KEY = "randr-decisions-v1";
const state = JSON.parse(localStorage.getItem(KEY) || "{}");   // {id: {choice, note}}
const save = () => localStorage.setItem(KEY, JSON.stringify(state));
const ids = Object.keys(META);
// a question rewritten since it was answered (rev in the YAML went up) is asked again; the old answer is kept as prev
const reask = {};
for (const id of ids) {
  const s = state[id];
  if (s && s.choice && (s.rev || 1) !== META[id].rev) { reask[id] = s.choice; s.prev = s.choice; delete s.choice; s.rev = META[id].rev; }
}
save();

function paint() {
  let n = 0;
  for (const id of ids) {
    const s = state[id] || {};
    const el = document.getElementById(id);
    const tag = document.querySelector('[data-state="' + id + '"]');
    if (s.choice) {
      n++;
      el.classList.add("chosen");
      tag.textContent = "Chosen: " + s.choice + (s.choice === META[id].rec ? " (recommended)" : "");
    } else {
      el.classList.remove("chosen");
      tag.textContent = reask[id] ? "Asked again: the question changed since you chose " + reask[id] : "Open";
      tag.classList.toggle("reask", !!reask[id]);
    }
  }
  document.getElementById("prog-text").textContent = n + " of " + ids.length + " chosen";
  document.getElementById("prog-bar").style.width = (100 * n / ids.length) + "%";
  applyFilter();
}

for (const id of ids) {
  const s = state[id] || {};
  if (s.choice) {
    const r = document.querySelector('input[name="' + id + '"][value="' + s.choice + '"]');
    if (r) r.checked = true;
  }
  const t = document.querySelector('[data-note="' + id + '"]');
  if (t && s.note) t.value = s.note;
}

document.addEventListener("change", e => {
  const t = e.target;
  if (t.type === "radio" && META[t.name]) {
    state[t.name] = Object.assign(state[t.name] || {}, {choice: t.value, rev: META[t.name].rev});
    delete reask[t.name];
    save(); paint();
  }
});
document.addEventListener("input", e => {
  const id = e.target.dataset && e.target.dataset.note;
  if (id) { state[id] = Object.assign(state[id] || {}, {note: e.target.value}); save(); }
});

document.querySelectorAll("[data-accept-group]").forEach(b => b.addEventListener("click", () => {
  const sec = b.closest("section");
  sec.querySelectorAll('.dec[data-stakes="default"]').forEach(el => {
    const id = el.dataset.id;
    if (!(state[id] && state[id].choice)) {
      state[id] = Object.assign(state[id] || {}, {choice: META[id].rec, rev: META[id].rev});
      const r = document.querySelector('input[name="' + id + '"][value="' + META[id].rec + '"]');
      if (r) r.checked = true;
    }
  });
  save(); paint();
}));

let filter = "all";
function applyFilter() {
  document.querySelectorAll(".dec").forEach(el => {
    const id = el.dataset.id;
    const hide = (filter === "judgment" && el.dataset.stakes !== "judgment")
      || (filter === "open" && state[id] && state[id].choice);
    el.hidden = !!hide;
  });
  document.querySelectorAll(".dflt-block").forEach(b => { b.hidden = filter === "judgment"; });
}
document.querySelectorAll(".btn.f").forEach(b => b.addEventListener("click", () => {
  filter = b.dataset.filter;
  document.querySelectorAll(".btn.f").forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
  applyFilter();
}));

document.getElementById("export").addEventListener("click", async () => {
  const lines = [], open = [];
  for (const id of ids) {
    const s = state[id] || {}, m = META[id];
    if (!s.choice) { open.push(id); continue; }
    let l = id + " " + m.title + ": " + s.choice + " (" + m.labels[s.choice] + ")";
    if (s.choice !== m.rec) l += " [not the recommendation: " + m.rec + "]";
    if (s.note && s.note.trim()) l += "\n    note: " + s.note.trim().replace(/\n/g, " ");
    lines.push(l);
  }
  let txt = "Decisions, Stage 2 curves and surfaces\n" + lines.join("\n");
  if (open.length) txt += "\nStill open: " + open.join(", ");
  const ta = document.getElementById("exp-txt");
  ta.value = txt;
  let msg = "Paste this into the conversation.";
  try { await navigator.clipboard.writeText(txt); msg = "Copied to the clipboard. Paste it into the conversation."; } catch (e) {}
  document.getElementById("exp-msg").textContent = msg;
  document.getElementById("exp-dlg").showModal();
  ta.select();
});

document.getElementById("reset").addEventListener("click", () => {
  if (!confirm("Clear all choices and notes on this board?")) return;
  for (const k of Object.keys(state)) delete state[k];
  save();
  document.querySelectorAll('.dec input[type="radio"]').forEach(r => { r.checked = false; });
  document.querySelectorAll("[data-note]").forEach(t => { t.value = ""; });
  paint();
});

paint();

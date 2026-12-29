const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (r.status === 204) return null;
  const body = await r.json();
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
  return body;
}

async function load() {
  const [h, docs] = await Promise.all([api("/api/health"), api("/api/documents")]);
  $("mode").textContent = `${h.embedder} · ${h.llm ? "LLM answers" : "extractive answers"}`;
  $("docs").textContent = docs.length;
  $("chunks").textContent = docs.reduce((a, d) => a + d.chunks, 0);
  $("list").innerHTML = docs.map((d) => `<tr><td>${esc(d.title)}</td><td class="r">${d.chunks}</td><td><code>${esc(d.embedder)}</code></td>
    <td><button class="pill" onclick="del(${d.id})">Delete</button></td></tr>`).join("") || '<tr><td colspan="4" class="empty">No notes yet. Drop some files above.</td></tr>';
}
window.del = (id) => api(`/api/documents/${id}`, { method: "DELETE" }).then(load);

async function upload(files) {
  const fd = new FormData();
  [...files].forEach((f) => fd.append("files", f));
  try { await api("/api/documents", { method: "POST", body: fd }); $("err").textContent = ""; } catch (e) { $("err").textContent = e.message; }
  load();
}

$("ask").onsubmit = async (e) => {
  e.preventDefault();
  try {
    const r = await api("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: $("q").value, mode: $("how").value }) });
    $("result").style.display = "";
    $("amode").textContent = r.mode;
    $("answer").innerHTML = esc(r.answer).replace(/\[(\d+)\]/g, '<span class="cite" onclick="document.getElementById(\'src$1\').scrollIntoView({behavior:\'smooth\'})">$1</span>');
    $("sources").innerHTML = r.citations.map((c) => `<div class="src" id="src${c.n}"><b>[${c.n}] ${esc(c.title)}</b>${c.heading ? " · " + esc(c.heading) : ""}${c.page ? " · p." + c.page : ""}
      <br><small>${esc(c.snippet)}…</small></div>`).join("");
    $("err").textContent = "";
  } catch (err) { $("err").textContent = err.message; }
};
const drop = $("drop");
drop.onclick = () => $("file").click();
$("file").onchange = (e) => upload(e.target.files);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("hover"); };
drop.ondragleave = () => drop.classList.remove("hover");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("hover"); upload(e.dataTransfer.files); };
load();

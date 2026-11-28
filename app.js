/* El transformer de El Bepi, che 'l core nel browser: inferenza caratter-per-caracter,
 * senzà librarie. I pesi i vien dal model.pt de training/, esportà in model.json. */

"use strict";

let MODEL = null;
let WEIGHTS = null;
let STOI = null;
let VOCAB = null;
let IDX_T = null;
let IDX_I = null;

const el = (id) => document.getElementById(id);

async function loadModel() {
  el("status").textContent = "Carico el model e 'l dizionario…";
  const [modelResponse, vocabResponse] = await Promise.all([fetch("model.json"), fetch("vocab.json")]);
  if (!modelResponse.ok) throw new Error("model.json no 'l se cata");
  MODEL = await modelResponse.json();
  WEIGHTS = MODEL.weights;
  STOI = new Map(MODEL.chars.map((ch, i) => [ch, i]));
  if (vocabResponse.ok) {
    VOCAB = await vocabResponse.json();
    IDX_T = new Map();
    IDX_I = new Map();
    for (const entry of VOCAB) {
      const t = normalize(entry.t);
      const i = normalize(entry.i);
      if (!IDX_T.has(t)) IDX_T.set(t, entry);
      if (!IDX_I.has(i)) IDX_I.set(i, entry);
    }
  }
  el("status").textContent =
    `Model pronto (${Object.keys(WEIGHTS).length} tensori)` +
    (VOCAB ? `, dizionario del 1904 nt' la memòria (${VOCAB.length.toLocaleString("it-IT")} parole).` : ".");
  el("input").disabled = false;
  el("send").disabled = false;
  el("input").focus();
}

function normalize(word) {
  return word
    .toLowerCase()
    .replace(/[ŋň]/g, "n")
    .replace(/[çć]/g, "c")
    .replace(/[şŝ]/g, "s")
    .replace(/[ţť]/g, "t")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/['’]/g, "");
}

function words(text) {
  return text.split(/[^a-zA-ZÀ-ɏŋç'’]+/).filter((word) => word.length > 2);
}

const STOP = new Set(
  ("che cossa cosa come se si dis dice dir vol dire significa vuol dialeto dialetto " +
    "trentin trentino trentina italian italiano vocabolario dizionario parola traduci " +
    "traduc en nel della per par con te me ghe el la i le un na bon bona sai dimmi " +
    "ciao salve scì no")
    .split(" ")
);

function findVocab(text) {
  if (!VOCAB) return [];
  const candidates = [];
  for (const match of text.matchAll(/['\"“”]([^'\"“”]{2,30})['\"“”]/g)) {
    if (!match[1].includes(" ")) candidates.push(match[1]);
  }
  candidates.push(...words(text));
  const found = [];
  const seen = new Set();
  for (const candidate of candidates) {
    const key = normalize(candidate);
    if (!key || seen.has(key) || STOP.has(key)) continue;
    let hit = IDX_I.get(key);
    let fromItalian = Boolean(hit);
    if (!hit) hit = IDX_T.get(key);
    if (hit && !seen.has(normalize(hit.t))) {
      seen.add(normalize(hit.t));
      found.push({ hit, fromItalian });
    }
    if (found.length >= 3) break;
  }
  return found;
}

function isVocabQuestion(text) {
  return /come se dis|come si dice|cossa vol dir|che vol dir|che vuol dire|cosa significa|che significa|traduc/i.test(text);
}

function dictionaryAnswer(found) {
  const { hit, fromItalian } = found[0];
  if (fromItalian) return `Se dis '${hit.t}' en dialeto trentin. 'L ghe l'à nt' el dizionario del 1904!`;
  return `'${hit.t}' en dialeto 'l vol dir '${hit.i}' en italian. L'è scrit lì nt' el vocabolario.`;
}

function renderPrompt(messages) {
  const last = messages[messages.length - 1];
  const current = `Utente: ${last.content}\n`;
  const tail = "El Bepi:";
  const budget = MODEL.config.block_size - current.length - tail.length - 1;

  const qas = findVocab(last.content).map(({ hit, fromItalian }) =>
    fromItalian
      ? `Utente: Come se dis '${hit.i}' en dialeto trentin?\nEl Bepi: Se dis '${hit.t}'.\n`
      : `Utente: Che significa la parola trentina ${hit.t}?\nEl Bepi: La vol dir ${hit.i}.\n`
  );

  let used = qas.join("").length;
  let history = "";
  for (let k = messages.length - 2; k >= 0 && used < budget; k--) {
    const message = messages[k];
    const piece = `${message.role === "user" ? "Utente" : "El Bepi"}: ${message.content}\n`;
    if (piece.length > budget - used) break;
    history = piece + history;
    used += piece.length;
  }
  return history + qas.join("") + current + tail;
}

function layernorm(x, prefix) {
  const n = x.length;
  const w = WEIGHTS[`${prefix}.weight`];
  const b = WEIGHTS[`${prefix}.bias`];
  let mean = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  let variance = 0;
  for (let i = 0; i < n; i++) variance += (x[i] - mean) ** 2;
  variance /= n;
  const std = Math.sqrt(variance + 1e-5);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = ((x[i] - mean) / std) * w[i] + b[i];
  return out;
}

function linear(x, weightKey, biasKey, outDim) {
  const inDim = x.length;
  const w = WEIGHTS[weightKey];
  const bias = WEIGHTS[biasKey];
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let sum = bias[o];
    const row = o * inDim;
    for (let i = 0; i < inDim; i++) sum += w[row + i] * x[i];
    out[o] = sum;
  }
  return out;
}

function gelu(x) {
  return x.map((v) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v ** 3))));
}

function attention(qkv, queryIndex, blockIndex) {
  const { n_head: H, n_embd: E } = MODEL.config;
  const dh = E / H;
  const out = new Float32Array(E);

  for (let h = 0; h < H; h++) {
    const q = new Float32Array(dh);
    for (let d = 0; d < dh; d++) q[d] = qkv[queryIndex * 3 * E + h * dh + d];

    const scores = new Float32Array(queryIndex + 1);
    let maxScore = -Infinity;
    for (let t = 0; t <= queryIndex; t++) {
      let score = 0;
      const kOffset = t * 3 * E + E + h * dh;
      for (let d = 0; d < dh; d++) score += q[d] * qkv[kOffset + d];
      score /= Math.sqrt(dh);
      scores[t] = score;
      if (score > maxScore) maxScore = score;
    }

    let sum = 0;
    for (let t = 0; t <= queryIndex; t++) {
      scores[t] = Math.exp(scores[t] - maxScore);
      sum += scores[t];
    }

    for (let d = 0; d < dh; d++) {
      let acc = 0;
      for (let t = 0; t <= queryIndex; t++) {
        acc += scores[t] * qkv[t * 3 * E + 2 * E + h * dh + d];
      }
      out[h * dh + d] = acc / sum;
    }
  }

  return linear(
    out,
    `blocks.${blockIndex}.attn.out_proj.weight`,
    `blocks.${blockIndex}.attn.out_proj.bias`,
    E
  );
}

function forward(contextIds) {
  const { n_layer, n_embd: E, block_size } = MODEL.config;
  const ids = contextIds.slice(-block_size);
  const L = ids.length;

  const tokenW = WEIGHTS["tokens.weight"];
  const posW = WEIGHTS["positions.weight"];
  let x = new Float32Array(L * E);
  for (let t = 0; t < L; t++) {
    for (let i = 0; i < E; i++) {
      x[t * E + i] = tokenW[ids[t] * E + i] + posW[t * E + i];
    }
  }

  for (let layer = 0; layer < n_layer; layer++) {
    const normed = new Array(L);
    for (let t = 0; t < L; t++) {
      normed[t] = layernorm(x.slice(t * E, (t + 1) * E), `blocks.${layer}.ln1`);
    }

    const qkv = new Float32Array(L * 3 * E);
    for (let t = 0; t < L; t++) {
      const projected = linear(
        normed[t],
        `blocks.${layer}.attn.in_proj_weight`,
        `blocks.${layer}.attn.in_proj_bias`,
        3 * E
      );
      qkv.set(projected, t * 3 * E);
    }

    for (let t = 0; t < L; t++) {
      const attended = attention(qkv, t, layer);
      for (let i = 0; i < E; i++) x[t * E + i] += attended[i];
    }

    for (let t = 0; t < L; t++) {
      const h = layernorm(x.slice(t * E, (t + 1) * E), `blocks.${layer}.ln2`);
      const hidden = gelu(linear(h, `blocks.${layer}.ff.0.weight`, `blocks.${layer}.ff.0.bias`, 4 * E));
      const ff = linear(hidden, `blocks.${layer}.ff.2.weight`, `blocks.${layer}.ff.2.bias`, E);
      for (let i = 0; i < E; i++) x[t * E + i] += ff[i];
    }
  }

  const last = layernorm(x.slice((L - 1) * E, L * E), "ln");
  return linear(last, "head.weight", "head.bias", MODEL.chars.length);
}

function sampleToken(logits, temperature, topK) {
  const scaled = Array.from(logits, (v) => v / temperature);
  const indexed = scaled.map((v, i) => [v, i]);
  indexed.sort((a, b) => b[0] - a[0]);
  const top = indexed.slice(0, topK);
  let sum = 0;
  for (const [v] of top) sum += Math.exp(v);
  let pick = Math.random() * sum;
  for (const [v, i] of top) {
    pick -= Math.exp(v);
    if (pick <= 0) return i;
  }
  return top[top.length - 1][1];
}

function addMessage(role, content) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "bepi"}`;
  div.textContent = content;
  el("messages").appendChild(div);
  el("messages").scrollTop = el("messages").scrollHeight;
  return div;
}

const TAUGHT_KEY = "bepi-insigna";

function getTaught() {
  try {
    return JSON.parse(localStorage.getItem(TAUGHT_KEY)) || [];
  } catch {
    return [];
  }
}

function updateTeachBar() {
  const taught = getTaught();
  el("teach-bar").hidden = taught.length === 0;
  el("teach-count").textContent =
    `Bepi l'à 'mparà ${taught.length} robe da te en 'sta machine. ` +
    "Scarga el file e mitlo nt' la cartèla training/data/ par farghe far i conti.";
}

function attachTeach(messageDiv, userText, bepiText) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "teach";
  button.textContent = "✍ No 'l dis ben: insegnale tu";
  button.addEventListener("click", () => {
    const form = document.createElement("div");
    form.className = "teach-form";
    const textarea = document.createElement("textarea");
    textarea.value = bepiText;
    textarea.maxLength = 500;
    textarea.placeholder = "Scriv cussì che l'à da dir…";
    const actions = document.createElement("div");
    actions.className = "teach-actions";
    const save = document.createElement("button");
    save.type = "button";
    save.textContent = "Él l'à da dir cussì";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Anula";
    actions.append(save, cancel);
    form.append(textarea, actions);
    button.replaceWith(form);
    textarea.focus();
    cancel.addEventListener("click", () => form.replaceWith(button));
    save.addEventListener("click", () => {
      const corrected = textarea.value.trim();
      if (!corrected) return;
      const pairs = getTaught();
      pairs.push({ user: userText, bepi: corrected });
      localStorage.setItem(TAUGHT_KEY, JSON.stringify(pairs));
      updateTeachBar();
      const done = document.createElement("span");
      done.className = "taught";
      done.textContent = "✓ L'à 'mparà: 'sta respuesta la sarà nt' el próssim adèstramnto";
      form.replaceWith(done);
    });
  });
  messageDiv.after(button);
}

el("teach-export").addEventListener("click", () => {
  const lines = getTaught().map((pair) =>
    JSON.stringify({
      messages: [
        { role: "user", content: pair.user },
        { role: "assistant", content: pair.bepi },
      ],
    })
  );
  const blob = new Blob([lines.join("\n") + "\n"], { type: "application/x-ndjson" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "bepi_insegna.jsonl";
  link.click();
  URL.revokeObjectURL(link.href);
});

async function reply(messages) {
  const thinking = addMessage("bepi", "El Bepi 'l pensa…");
  await new Promise((resolve) => setTimeout(resolve, 30));

  const last = messages[messages.length - 1];
  const found = findVocab(last.content);
  if (isVocabQuestion(last.content) && found.length > 0) {
    thinking.textContent = dictionaryAnswer(found);
    attachTeach(thinking, last.content, thinking.textContent);
    return;
  }

  const context = renderPrompt(messages)
    .split("")
    .map((ch) => STOI.get(ch))
    .filter((id) => id !== undefined);

  let text = "";
  const maxNew = 220;
  for (let step = 0; step < maxNew; step++) {
    const logits = forward(context);
    const next = sampleToken(logits, 0.8, 30);
    context.push(next);
    text += MODEL.chars[next];
    const stop = text.indexOf("\nUtente");
    if (stop !== -1) {
      text = text.slice(0, stop);
      break;
    }
    thinking.textContent = text;
    el("messages").scrollTop = el("messages").scrollHeight;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  thinking.textContent = text.trim() || "… (el model no 'l gha gnènt da dì)";
  const lastUser = [...messages].reverse().find((m) => m.role === "user");
  if (lastUser) attachTeach(thinking, lastUser.content, thinking.textContent);
}

const history = [];

el("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = el("input");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  addMessage("user", question);
  history.push({ role: "user", content: question });
  await reply(history);
});

loadModel()
  .then(updateTeachBar)
  .catch((error) => {
    el("status").textContent = `Errore: ${error.message}`;
  });

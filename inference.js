// Frozen In Flames LLM: browser inference for the owned checkpoint.
// Owned architecture, own byte-level BPE tokenizer, trained only on
// Aries Hilton's corpus. No third-party model, tokenizer, or weights.
// Weights ship int8-quantized per row (weights.bin + manifest.json);
// inference runs entirely client-side with a KV cache.

export const CFG = {
  vocab: 8192, embd: 384, layers: 8, heads: 6, headDim: 64,
  hidden: 1024, ctx: 512,
};

const SPLIT_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+/g;

export class Tokenizer {
  constructor(data) {
    this.merges = new Map(); // "a,b" -> new id (also the merge rank)
    this.vocab = [];
    for (let i = 0; i < 256; i++) this.vocab.push(Uint8Array.of(i));
    for (const [a, b, n] of data.merges) {
      this.merges.set(a + "," + b, n);
      const va = this.vocab[a], vb = this.vocab[b];
      const v = new Uint8Array(va.length + vb.length);
      v.set(va); v.set(vb, va.length);
      this.vocab[n] = v;
    }
    this.specials = data.specials;
    const base = 256 + data.merges.length;
    this.specialIds = new Map(data.specials.map((s, i) => [s, base + i]));
    this.idToSpecial = new Map([...this.specialIds].map(([s, i]) => [i, s]));
    this.endId = this.specialIds.get("<|endoftext|>");
  }
  encodeChunk(chunk) {
    let ids = [...new TextEncoder().encode(chunk)];
    while (ids.length >= 2) {
      let bestRank = Infinity, bestI = -1;
      for (let i = 0; i < ids.length - 1; i++) {
        const r = this.merges.get(ids[i] + "," + ids[i + 1]);
        if (r !== undefined && r < bestRank) { bestRank = r; bestI = i; }
      }
      if (bestI < 0) break;
      ids = [...ids.slice(0, bestI), bestRank, ...ids.slice(bestI + 2)];
    }
    return ids;
  }
  encode(text) {
    const out = [];
    const parts = text.split(new RegExp("(" +
      this.specials.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")"));
    for (const part of parts) {
      if (!part) continue;
      if (this.specialIds.has(part)) { out.push(this.specialIds.get(part)); continue; }
      for (const chunk of part.match(SPLIT_RE) || []) out.push(...this.encodeChunk(chunk));
    }
    return out;
  }
  decode(ids) {
    const dec = new TextDecoder("utf-8", { fatal: false });
    let out = "", buf = [];
    const flush = () => { if (buf.length) { out += dec.decode(Uint8Array.from(buf)); buf = []; } };
    for (const id of ids) {
      if (this.idToSpecial.has(id)) { flush(); out += this.idToSpecial.get(id); }
      else if (this.vocab[id]) buf.push(...this.vocab[id]);
    }
    flush();
    return out;
  }
}

// matvec: out[r] = scale[r] * sum_c q[r*cols+c] * x[c], q int8
function matvec(q, scales, x, rows, cols, out) {
  for (let r = 0; r < rows; r++) {
    const base = r * cols;
    let s = 0;
    for (let c = 0; c < cols; c++) s += q[base + c] * x[c];
    out[r] = s * scales[r];
  }
  return out;
}

function rmsnorm(x, w, out) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const inv = 1 / Math.sqrt(ss / x.length + 1e-6);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * inv * w[i];
  return out;
}

export class Model {
  // manifest: {tensors: {name: {shape, offset, scaleOffset, rows}}}
  // bin: ArrayBuffer with int8 tensor data followed by float32 scales
  constructor(manifest, bin) {
    this.manifest = manifest;
    this.bin = bin;
    this.tensors = {};
    for (const [name, t] of Object.entries(manifest.tensors)) {
      const count = t.shape.reduce((a, b) => a * b, 1);
      const rows = t.shape.length > 1 ? t.shape[0] : count;
      this.tensors[name] = {
        shape: t.shape, rows, cols: count / rows,
        q: new Int8Array(bin, t.offset, count),
        scales: new Float32Array(bin, t.scaleOffset, rows),
      };
    }
    // Dequantize embedding once (tied lm_head): lookup + logits.
    const emb = this.tensors["tok_emb.weight"];
    this.emb = new Float32Array(emb.rows * emb.cols);
    for (let r = 0; r < emb.rows; r++) {
      const s = emb.scales[r], base = r * emb.cols;
      for (let c = 0; c < emb.cols; c++) this.emb[base + c] = emb.q[base + c] * s;
    }
    // Dequantize 1D norm weights.
    this.norms = {};
    for (const [name, t] of Object.entries(this.tensors)) {
      if (t.shape.length === 1) {
        const w = new Float32Array(t.rows);
        for (let i = 0; i < t.rows; i++) w[i] = t.q[i] * t.scales[i];
        this.norms[name] = w;
      }
    }
    this.reset();
  }
  reset() {
    const { layers, ctx, embd } = CFG;
    this.kCache = Array.from({ length: layers }, () => new Float32Array(ctx * embd));
    this.vCache = Array.from({ length: layers }, () => new Float32Array(ctx * embd));
    this.pos = 0;
    // reusable buffers
    this.x = new Float32Array(CFG.embd);
    this.h = new Float32Array(CFG.embd);
    this.qkv = new Float32Array(3 * CFG.embd);
    this.attnOut = new Float32Array(CFG.embd);
    this.proj = new Float32Array(CFG.embd);
    this.gate = new Float32Array(CFG.hidden);
    this.up = new Float32Array(CFG.hidden);
    this.act = new Float32Array(CFG.hidden);
    this.down = new Float32Array(CFG.embd);
    this.logits = new Float32Array(CFG.vocab);
    this.scores = new Float32Array(CFG.ctx);
  }
  // Feed one token, return logits for the next token.
  forward(id) {
    const { embd, heads, headDim, layers } = CFG;
    const pos = this.pos;
    if (pos >= CFG.ctx) throw new Error("context full");
    this.x.set(this.emb.subarray(id * embd, id * embd + embd));
    // RoPE tables for this position
    const cos = new Float32Array(headDim / 2), sin = new Float32Array(headDim / 2);
    for (let i = 0; i < headDim / 2; i++) {
      const f = pos / Math.pow(10000, (2 * i) / headDim);
      cos[i] = Math.cos(f); sin[i] = Math.sin(f);
    }
    for (let L = 0; L < layers; L++) {
      const p = `blocks.${L}.`;
      rmsnorm(this.x, this.norms[p + "norm1.weight"], this.h);
      const qkvT = this.tensors[p + "attn.qkv.weight"];
      matvec(qkvT.q, qkvT.scales, this.h, 3 * embd, embd, this.qkv);
      // RoPE on q (offset 0) and k (offset embd), per head, even/odd pairs
      for (const off of [0, embd]) {
        for (let hd = 0; hd < heads; hd++) {
          const b = off + hd * headDim;
          for (let i = 0; i < headDim / 2; i++) {
            const a = this.qkv[b + 2 * i], c = this.qkv[b + 2 * i + 1];
            this.qkv[b + 2 * i] = a * cos[i] - c * sin[i];
            this.qkv[b + 2 * i + 1] = a * sin[i] + c * cos[i];
          }
        }
      }
      const K = this.kCache[L], V = this.vCache[L];
      K.set(this.qkv.subarray(embd, 2 * embd), pos * embd);
      V.set(this.qkv.subarray(2 * embd, 3 * embd), pos * embd);
      // attention
      this.attnOut.fill(0);
      const scale = 1 / Math.sqrt(headDim);
      for (let hd = 0; hd < heads; hd++) {
        const qb = hd * headDim;
        let max = -Infinity;
        for (let t = 0; t <= pos; t++) {
          const kb = t * embd + qb;
          let s = 0;
          for (let i = 0; i < headDim; i++) s += this.qkv[qb + i] * K[kb + i];
          s *= scale;
          this.scores[t] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { this.scores[t] = Math.exp(this.scores[t] - max); sum += this.scores[t]; }
        for (let t = 0; t <= pos; t++) {
          const w = this.scores[t] / sum, vb = t * embd + qb;
          for (let i = 0; i < headDim; i++) this.attnOut[qb + i] += w * V[vb + i];
        }
      }
      const projT = this.tensors[p + "attn.proj.weight"];
      matvec(projT.q, projT.scales, this.attnOut, embd, embd, this.proj);
      for (let i = 0; i < embd; i++) this.x[i] += this.proj[i];
      // MLP SwiGLU
      rmsnorm(this.x, this.norms[p + "norm2.weight"], this.h);
      const gateT = this.tensors[p + "mlp.gate.weight"];
      const upT = this.tensors[p + "mlp.up.weight"];
      const downT = this.tensors[p + "mlp.down.weight"];
      matvec(gateT.q, gateT.scales, this.h, CFG.hidden, embd, this.gate);
      matvec(upT.q, upT.scales, this.h, CFG.hidden, embd, this.up);
      for (let i = 0; i < CFG.hidden; i++) {
        const g = this.gate[i];
        this.act[i] = (g / (1 + Math.exp(-g))) * this.up[i];
      }
      matvec(downT.q, downT.scales, this.act, embd, CFG.hidden, this.down);
      for (let i = 0; i < embd; i++) this.x[i] += this.down[i];
    }
    rmsnorm(this.x, this.norms["final_norm.weight"], this.h);
    // tied lm_head: logits = emb @ h
    for (let r = 0; r < CFG.vocab; r++) {
      const base = r * embd;
      let s = 0;
      for (let c = 0; c < embd; c++) s += this.emb[base + c] * this.h[c];
      this.logits[r] = s;
    }
    this.pos++;
    return this.logits;
  }
}

export function sample(logits, temperature = 0.8, topK = 40, rand = Math.random) {
  const idx = [...logits.keys()].sort((a, b) => logits[b] - logits[a]).slice(0, topK);
  const max = logits[idx[0]] / temperature;
  let sum = 0;
  const probs = idx.map(i => { const p = Math.exp(logits[i] / temperature - max); sum += p; return p; });
  let r = rand() * sum;
  for (let i = 0; i < idx.length; i++) { r -= probs[i]; if (r <= 0) return idx[i]; }
  return idx[idx.length - 1];
}

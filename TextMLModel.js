// TextMLModel.js - STEP 2: genuine machine learning written from scratch (no libraries, no cloud APIs).
// Trains in the browser at page load from CASE.training (labelled example texts in CaseKnowledge.js).
const LABELS = Object.keys(CASE.training);
const DOCS = LABELS.flatMap(l => CASE.training[l].map(t => [NLP.analyse(t).tokens, l, t]));   // [tokens, label, text]
const VOCAB = [...new Set(DOCS.flatMap(d => d[0]))];
const softmax = o => { const m = Math.max(...Object.values(o)), e = {}; let z = 0; for (const k in o) { e[k] = Math.exp(o[k] - m); z += e[k]; } for (const k in e) e[k] /= z; return e; };
const cos = (a, b) => { let d = 0, x = 0, y = 0; for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; x += a[i] * a[i]; y += b[i] * b[i]; } return d / (Math.sqrt(x * y) || 1); };
const IDF = {}; VOCAB.forEach(w => IDF[w] = Math.log((1 + DOCS.length) / (1 + DOCS.filter(d => d[0].includes(w)).length)) + 1);
const vec = toks => VOCAB.map(w => toks.filter(t => t === w).length * IDF[w]);   // TF-IDF vector

// Multi-Layer Perceptron: hashed word + character-trigram input -> 10 tanh hidden units -> softmax. Trained with back-propagation.
const ML = (() => {
  const D = 128, H = 10, L = LABELS.length; let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - .5; };
  const hash = s => { let h = 0; for (const c of s) h = (h * 31 + c.charCodeAt(0)) >>> 0; return h % D; };
  const vz = text => { const a = NLP.analyse(text), x = Array(D).fill(0); a.tokens.forEach(w => { x[hash('w' + w)]++; const p = '#' + w + '#'; for (let i = 0; i < p.length - 2; i++) x[hash(p.slice(i, i + 3))] += .5; }); const m = Math.max(1, ...x); return x.map(v => v / m); };
  const W1 = Array.from({ length: H }, () => Array.from({ length: D }, rnd)), b1 = Array(H).fill(0), W2 = Array.from({ length: L }, () => Array.from({ length: H }, rnd)), b2 = Array(L).fill(0);
  const fwd = x => { const h = W1.map((r, i) => Math.tanh(b1[i] + r.reduce((s, w, j) => s + w * x[j], 0))); const o = W2.map((r, k) => b2[k] + r.reduce((s, w, i) => s + w * h[i], 0)); const m = Math.max(...o), e = o.map(v => Math.exp(v - m)), z = e.reduce((a, b) => a + b); return { h, p: e.map(v => v / z) }; };
  const X = DOCS.map(d => [vz(d[2]), LABELS.indexOf(d[1])]);
  for (let ep = 0; ep < 300; ep++) X.forEach(([x, y]) => {
    const { h, p } = fwd(x), lr = .3, dO = p.map((v, k) => v - (k === y ? 1 : 0)), dH = h.map((hv, i) => (1 - hv * hv) * dO.reduce((s, d, k) => s + d * W2[k][i], 0));
    for (let k = 0; k < L; k++) { for (let i = 0; i < H; i++) W2[k][i] -= lr * dO[k] * h[i]; b2[k] -= lr * dO[k]; }
    for (let i = 0; i < H; i++) { for (let j = 0; j < D; j++) W1[i][j] -= lr * dH[i] * x[j]; b1[i] -= lr * dH[i]; }
  });
  return { name: 'MLP (n-gram ' + D + '-' + H + '-' + L + ')', classify(t) { const { p } = fwd(vz(t)), o = {}; LABELS.forEach((l, k) => o[l] = p[k]); return o; } };
})();

// Nonogram: belief propagation over clue automata (seeded restarts,
// reinforcement) + exact DFS repair. Deterministic work budget.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const AL = new Float64Array(7680), BE = new Float64Array(7680);
const INP = new Float64Array(80), EXT = new Float64Array(80), PP = new Float64Array(80);
const FORCED = new Int8Array(80), FWB = new Array(80), BWB = new Array(80);
function mk(clue, cells) { // automaton: s=off[j]+r, transitions keep s or s+1
 const k = clue.length, off = [0];
 for (let j = 0; j < k; j++) off.push(off[j] + clue[j] + 1);
 const S = off[k] + 1, t0 = new Int16Array(S).fill(-1), t1 = new Int16Array(S).fill(-1);
 const acc = new Uint8Array(S);
 for (let j = 0; j < k; j++) for (let r = 0; r <= clue[j]; r++) {
  const s = off[j] + r;
  if (r === 0) { t0[s] = s; t1[s] = s + 1; }
  else if (r < clue[j]) t1[s] = s + 1;
  else t0[s] = s + 1;
 }
 t0[S - 1] = S - 1; acc[S - 1] = 1;
 if (k > 0) acc[S - 2] = 1;
 let m0s = 0n, m0a = 0n, m1a = 0n, accM = 0n;
 for (let s = 0; s < S; s++) {
  const bit = 1n << BigInt(s);
  if (t0[s] === s) m0s |= bit; else if (t0[s] === s + 1) m0a |= bit;
  if (t1[s] === s + 1) m1a |= bit;
  if (acc[s]) accM |= bit;
 }
 return { clue, cells, n: cells.length, S, t0, t1, acc, amin: k ? S - 2 : 0, m0s, m0a, m1a, accM };
}
function parse(text) {
 const ls = text.trim().split('\n').map((s) => s.trim());
 const [W, H] = ls[0].split(/\s+/).map(Number);
 const clue = (s) => { const a = s.split(/\s+/).map(Number); return a.length === 1 && a[0] === 0 ? [] : a; };
 const lines = [];
 let filled = 0;
 for (let y = 0; y < H; y++) {
  const c = clue(ls[1 + y]), cells = new Int32Array(W);
  for (const v of c) filled += v;
  for (let x = 0; x < W; x++) cells[x] = y * W + x;
  lines.push(mk(c, cells));
 }
 for (let x = 0; x < W; x++) {
  const cells = new Int32Array(H);
  for (let y = 0; y < H; y++) cells[y] = y * W + x;
  lines.push(mk(clue(ls[1 + H + x]), cells));
 }
 return { W, H, lines, density: filled / (W * H) };
}
function bad(P, g) {
 let n = 0;
 for (const ln of P.lines) {
  let j = 0, run = 0, ok = true;
  for (let i = 0; i <= ln.n; i++) {
   if (i < ln.n && g[ln.cells[i]] > 0) run++;
   else if (run > 0) { if (ln.clue[j++] !== run) { ok = false; break; } run = 0; }
  }
  if (!ok || j !== ln.clue.length) n++;
 }
 return n;
}
function lb(ln) { // BP factor: INP in, EXT out, forward-backward
 const { n, S, t0, t1, acc, amin } = ln;
 AL[0] = 1;
 for (let i = 0; i < n; i++) {
  let p = 1 / (1 + Math.exp(-clamp(INP[i], -30, 30)));
  p = clamp(p, 1e-12, 1 - 1e-12); PP[i] = p;
  const q = 1 - p, lo = Math.max(0, amin - (n - i)), hi = Math.min(S - 1, i);
  const a0 = i * S, a1 = (i + 1) * S;
  const lo2 = Math.max(0, amin - (n - i - 1)), hi2 = Math.min(S - 1, i + 1);
  AL.fill(0, a1 + lo, a1 + hi2 + 1);
  let sum = 0;
  for (let s = lo; s <= hi; s++) {
   const a = AL[a0 + s]; if (!a) continue;
   const u = t0[s], v = t1[s];
   if (u >= 0) { const w = a * q; AL[a1 + u] += w; if (u >= lo2) sum += w; }
   if (v >= 0) { const w = a * p; AL[a1 + v] += w; sum += w; }
  }
  if (sum > 0) for (let s = lo2; s <= hi2; s++) AL[a1 + s] /= sum;
 }
 {
  const lo = Math.max(0, amin), hi = Math.min(S - 1, n);
  let sum = 0;
  for (let s = lo; s <= hi; s++) { BE[n * S + s] = acc[s]; sum += acc[s]; }
  if (lo > 0) BE[n * S + lo - 1] = 0;
  if (sum > 0) for (let s = lo; s <= hi; s++) BE[n * S + s] /= sum;
 }
 for (let i = n - 1; i >= 0; i--) {
  const p = PP[i], q = 1 - p, lo = Math.max(0, amin - (n - i)), hi = Math.min(S - 1, i);
  const b0 = i * S, b1 = (i + 1) * S;
  let fm = 0, em = 0, sum = 0;
  for (let s = lo; s <= hi; s++) {
   const u = t0[s], v = t1[s], a = AL[b0 + s];
   let b = 0;
   if (u >= 0) { const w = q * BE[b1 + u]; b += w; em += a * w; }
   if (v >= 0) { const w = p * BE[b1 + v]; b += w; fm += a * w; }
   BE[b0 + s] = b; sum += b;
  }
  if (lo > 0) BE[b0 + lo - 1] = 0;
  if (sum > 0) for (let s = lo; s <= hi; s++) BE[b0 + s] /= sum;
  EXT[i] = fm <= 0 ? -25 : em <= 0 ? 25 : clamp(Math.log(fm / em) - INP[i], -25, 25);
 }
}
function rng(seed) {
 let a = seed >>> 0;
 return () => {
  a = (a + 0x6d2b79f5) >>> 0;
  let t = Math.imul(a ^ (a >>> 15), a | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
 };
}
function bp(P, cfg, iters) { // cfg [damp,scale,amp,seed,reinf?]
 const { W, H } = P, N = W * H, [damp, scale, amp, seed, reinf] = cfg;
 const Rm = new Float64Array(N), Cm = new Float64Array(N), L = new Float64Array(N);
 const prior = Math.log(P.density / (1 - P.density));
 let bias = null;
 if (amp > 0 || reinf) {
  bias = new Float64Array(N);
  if (amp > 0) { const r = rng(seed); for (let i = 0; i < N; i++) bias[i] = (r() * 2 - 1) * amp; }
 }
 let best = null, bestBad = 1e9, bestL = null, prev = null, stable = 0;
 const check = () => {
  const g = new Int8Array(N);
  let sat = 0;
  for (let i = 0; i < N; i++) {
   L[i] = prior + Rm[i] + Cm[i] + (bias ? bias[i] : 0);
   g[i] = L[i] >= 0 ? 1 : -1;
   if (Math.abs(L[i]) > 6) sat++;
  }
  const b = bad(P, g);
  if (b < bestBad) { bestBad = b; best = g; bestL = L.slice(); }
  let same = prev !== null;
  if (same) for (let i = 0; i < N; i++) if (g[i] !== prev[i]) { same = false; break; }
  stable = same ? stable + 1 : 0;
  prev = g;
  return { b, sat: sat / N };
 };
 for (let iter = 0; iter < iters; iter++) {
  for (let li = 0; li < H + W; li++) {
   const ln = P.lines[li], own = li < H ? Rm : Cm, other = li < H ? Cm : Rm;
   for (let i = 0; i < ln.n; i++) { const c = ln.cells[i]; INP[i] = prior + other[c] + (bias ? bias[c] : 0); }
   lb(ln);
   for (let i = 0; i < ln.n; i++) { const c = ln.cells[i]; own[c] = damp * own[c] + (1 - damp) * scale * EXT[i]; }
  }
  if (iter % 5 === 4 || iter === iters - 1) {
   const { b, sat } = check();
   if (b === 0 || (stable >= 3 && sat > 0.97)) break;
   if (iter >= 44 && bestBad > (W + H) * 0.7 && sat < 0.5) break;
   if (reinf) for (let i = 0; i < N; i++) bias[i] += reinf * Math.tanh(L[i] / 2);
  }
 }
 check();
 return { L: bestL ?? L, best, bestBad };
}
function lf(ln, grid) { // exact propagation, bitsets; FORCED 0=free
 const { n, cells, m0s, m0a, m1a, accM } = ln;
 FWB[0] = 1n;
 for (let i = 0; i < n; i++) {
  const gv = grid[cells[i]], fw = FWB[i];
  let next = 0n;
  if (gv <= 0) next |= (fw & m0s) | ((fw & m0a) << 1n);
  if (gv >= 0) next |= (fw & m1a) << 1n;
  if (next === 0n) return false;
  FWB[i + 1] = next;
 }
 BWB[n] = FWB[n] & accM;
 if (BWB[n] === 0n) return false;
 for (let i = n - 1; i >= 0; i--) {
  const gv = grid[cells[i]], bw = BWB[i + 1], bws = bw >> 1n;
  let prev = 0n;
  if (gv <= 0) prev |= (bw & m0s) | (bws & m0a);
  if (gv >= 0) prev |= bws & m1a;
  prev &= FWB[i];
  if (prev === 0n) return false;
  BWB[i] = prev;
 }
 for (let i = 0; i < n; i++) {
  const gv = grid[cells[i]], fw = FWB[i], bw = BWB[i + 1], bws = bw >> 1n;
  const canE = gv <= 0 && ((fw & m0s & bw) | (fw & m0a & bws)) !== 0n;
  const canF = gv >= 0 && (fw & m1a & bws) !== 0n;
  if (!canE && !canF) return false;
  FORCED[i] = canF && !canE ? 1 : canE && !canF ? -1 : 0;
 }
 return true;
}
function rp(P, L, thr, budget) { // DFS repair, fix |L|>thr
 const { W, H } = P, N = W * H, NL = H + W, grid = new Int8Array(N);
 let initU = 0;
 for (let i = 0; i < N; i++) {
  if (Math.abs(L[i]) > thr) grid[i] = L[i] >= 0 ? 1 : -1;
  else initU++;
 }
 const lineUnk = new Int16Array(NL);
 for (let li = 0; li < NL; li++) {
  const ln = P.lines[li];
  for (let i = 0; i < ln.n; i++) if (grid[ln.cells[i]] === 0) lineUnk[li]++;
 }
 const trail = [], queue = [], inQ = new Uint8Array(NL);
 let qh = 0, nodes = 0, over = false;
 const enqueue = (li) => { if (!inQ[li]) { inQ[li] = 1; queue.push(li); } };
 const clearQ = () => { queue.length = 0; qh = 0; inQ.fill(0); };
 for (let li = 0; li < NL; li++) enqueue(li);
 function propagate() {
  while (qh < queue.length) {
   const li = queue[qh++]; inQ[li] = 0;
   const ln = P.lines[li];
   if (!lf(ln, grid)) { clearQ(); return false; }
   for (let i = 0; i < ln.n; i++) {
    const f = FORCED[i], cell = ln.cells[i];
    if (f !== 0 && grid[cell] === 0) {
     grid[cell] = f; trail.push(cell);
     lineUnk[(cell / W) | 0]--; lineUnk[H + (cell % W)]--;
     enqueue(li < H ? H + (cell % W) : (cell / W) | 0);
    }
   }
  }
  clearQ();
  return true;
 }
 function dfs() {
  if (++nodes > budget) { over = true; return null; }
  if (!propagate()) return null;
  if (trail.length >= initU) return bad(P, grid) === 0 ? grid.slice() : null;
  let bl = -1, bc = 1e9;
  for (let li = 0; li < NL; li++)
   if (lineUnk[li] > 0 && lineUnk[li] < bc) { bc = lineUnk[li]; bl = li; }
  const ln = P.lines[bl];
  let cell = -1, bs = -1;
  for (let i = 0; i < ln.n; i++) {
   const c = ln.cells[i];
   if (grid[c] === 0 && Math.abs(L[c]) > bs) { bs = Math.abs(L[c]); cell = c; }
  }
  const first = L[cell] >= 0 ? 1 : -1, mark = trail.length;
  for (const v of [first, -first]) {
   grid[cell] = v; trail.push(cell);
   lineUnk[(cell / W) | 0]--; lineUnk[H + (cell % W)]--;
   enqueue((cell / W) | 0); enqueue(H + (cell % W));
   const r = dfs();
   if (r) return r;
   if (over) return null;
   while (trail.length > mark) {
    const c = trail.pop();
    grid[c] = 0; lineUnk[(c / W) | 0]++; lineUnk[H + (c % W)]++;
   }
   clearQ();
  }
  return null;
 }
 return { grid: dfs(), over, nodes };
}
const CONFIGS = [
 [0.5, 1, 0, 1], [0.3, 1, 0.6, 11], [0.2, 1, 0.3, 44], [0.35, 0.95, 1.2, 55],
 [0.25, 0.9, 0.4, 22], [0.5, 1, 0, 1, 0.1], [0.35, 1, 0.5, 99, 0.12], [0.4, 1, 0.8, 123],
];
const LONG = [
 [0.5, 1, 0, 1], [0.3, 1, 0.6, 11], [0.2, 1, 0.3, 44], [0.65, 1, 0, 1],
 [0.35, 1, 0.5, 99, 0.12], [0.45, 1, 0.4, 777], [0.4, 1, 0.7, 201], [0.45, 1.05, 0.3, 203],
];
let work = 0;
function ms(P) {
 const N = P.W * P.H, nodeCap = N > 2500 ? 2600 : N > 900 ? 2500 : 6000;
 const S = { N, best: null, bestBad: 1e9, solved: null, nb: N > 2500 ? 30000 : 20000 };
 S.attempt = (cfg, iters) => {
  work += iters * N;
  const r = bp(P, cfg, iters);
  if (r.bestBad < S.bestBad) { S.bestBad = r.bestBad; S.best = r.best; }
  if (S.bestBad === 0) { S.solved = S.best; return; }
  if (r.bestBad > 45) return;
  for (const thr of [6, 4, 3]) {
   if (S.nb <= 0) break;
   let unknown = 0;
   for (let i = 0; i < N; i++) if (Math.abs(r.L[i]) <= thr) unknown++;
   if (unknown > (N > 2500 ? 550 : 400)) continue;
   const q = rp(P, r.L, thr, Math.min(nodeCap, S.nb));
   S.nb -= q.nodes;
   work += q.nodes * 60;
   if (q.grid) { S.solved = q.grid; return; }
   if (q.over) break;
  }
 };
 return S;
}
const jobs = [];
for (const id of readdirSync(IN).sort()) {
 try {
  const P = parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  jobs.push({ id, P, S: ms(P) });
 } catch { jobs.push({ id, P: null, S: null }); }
}
for (const j of jobs) {
 if (!j.S) continue;
 const N = j.S.N, iters = N <= 900 ? 70 : N <= 2500 ? 55 : 70;
 const maxRuns = N > 2500 ? 8 : N > 900 ? 4 : 5;
 for (let run = 0; run < maxRuns && !j.S.solved; run++) j.S.attempt(CONFIGS[run], iters);
}
for (const cfg of LONG) for (const j of jobs) {
 if (!j.S || j.S.solved || j.S.N <= 900) continue;
 if (work + 160 * j.S.N <= 11000000) j.S.attempt(cfg, 160);
}
for (const j of jobs) {
 let out;
 if (j.P && j.S.best) {
  const g = j.S.solved ?? j.S.best, rows = [];
  for (let y = 0; y < j.P.H; y++) {
   let s = '';
   for (let x = 0; x < j.P.W; x++) s += g[y * j.P.W + x] > 0 ? '#' : '.';
   rows.push(s);
  }
  out = rows.join('\n') + '\n';
 } else {
  const ls = readFileSync(join(IN, j.id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [W, H] = ls[0].split(/\s+/).map(Number);
  out = Array.from({ length: H }, () => '.'.repeat(W)).join('\n') + '\n';
 }
 mkdirSync(join(OUT, j.id), { recursive: true });
 writeFileSync(join(OUT, j.id, 'solution.txt'), out);
}

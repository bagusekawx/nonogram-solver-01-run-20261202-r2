// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Reads $MAKEFUN_INPUT_DIR/<id>/puzzle.txt for i001..i010 and writes
// $MAKEFUN_OUTPUT_DIR/<id>/solution.txt. Pure DP line propagation plus
// deterministic backtracking search with a fixed work budget (no clocks,
// no randomness) so two runs always write identical bytes.

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

type Clue = number[];

interface Puzzle {
  w: number;
  h: number;
  rowClues: Clue[];
  colClues: Clue[];
}

function parseClueLine(line: string): Clue {
  const t = line.trim();
  if (t === "" || t === "0") return [];
  return t.split(/\s+/).map((s) => parseInt(s, 10));
}

function loadPuzzle(path: string): Puzzle {
  const lines = readFileSync(path, "utf8").split("\n");
  const [w, h] = lines[0].trim().split(/\s+/).map((s) => parseInt(s, 10));
  const rowClues: Clue[] = [];
  for (let r = 0; r < h; r++) rowClues.push(parseClueLine(lines[1 + r] ?? ""));
  const colClues: Clue[] = [];
  for (let c = 0; c < w; c++) colClues.push(parseClueLine(lines[1 + h + c] ?? ""));
  return { w, h, rowClues, colClues };
}

// Encode a DP state (blockIndex, runLength) as one integer.
function enc(bi: number, run: number): number {
  return bi * 128 + run;
}

// Solve one line. cells: array of UNKNOWN/EMPTY/FILLED (length n).
// Returns the forced values array (same encoding), or null on contradiction.
function solveLine(cells: Int8Array, clue: Clue): Int8Array | null {
  const n = cells.length;
  const k = clue.length;

  // forward[pos] = set of states reachable before consuming cell pos.
  const forward: Set<number>[] = [];
  forward.push(new Set([enc(0, 0)]));
  for (let pos = 0; pos < n; pos++) {
    const cur = forward[pos];
    const next = new Set<number>();
    const v = cells[pos];
    for (const s of cur) {
      const bi = Math.floor(s / 128);
      const run = s % 128;
      if (v !== FILLED) {
        // place empty
        if (run === 0) next.add(enc(bi, 0));
        else if (bi < k && run === clue[bi]) next.add(enc(bi + 1, 0));
      }
      if (v !== EMPTY) {
        // place filled
        if (bi < k && run < clue[bi]) next.add(enc(bi, run + 1));
      }
    }
    if (next.size === 0) return null;
    forward.push(next);
  }

  // accept states at pos n: all blocks placed, not mid-block.
  const accept = new Set<number>();
  accept.add(enc(k, 0));
  if (k > 0) accept.add(enc(k - 1, clue[k - 1]));

  // backward[pos] = set of states at pos that can still reach an accept state.
  const backward: Set<number>[] = new Array(n + 1);
  backward[n] = new Set([...forward[n]].filter((s) => accept.has(s)));
  if (backward[n].size === 0) return null;
  for (let pos = n - 1; pos >= 0; pos--) {
    const feas = new Set<number>();
    const v = cells[pos];
    for (const s of forward[pos]) {
      const bi = Math.floor(s / 128);
      const run = s % 128;
      let ok = false;
      if (v !== FILLED) {
        if (run === 0 && backward[pos + 1].has(enc(bi, 0))) ok = true;
        else if (bi < k && run === clue[bi] && backward[pos + 1].has(enc(bi + 1, 0))) ok = true;
      }
      if (!ok && v !== EMPTY) {
        if (bi < k && run < clue[bi] && backward[pos + 1].has(enc(bi, run + 1))) ok = true;
      }
      if (ok) feas.add(s);
    }
    if (feas.size === 0) return null;
    backward[pos] = feas;
  }

  // For each cell, see whether empty / filled transitions exist on some
  // valid path. Exactly one option => forced.
  const out = new Int8Array(n);
  for (let pos = 0; pos < n; pos++) {
    if (cells[pos] !== UNKNOWN) {
      out[pos] = cells[pos];
      continue;
    }
    let canEmpty = false;
    let canFilled = false;
    for (const s of backward[pos]) {
      const bi = Math.floor(s / 128);
      const run = s % 128;
      if (run === 0 && backward[pos + 1].has(enc(bi, 0))) canEmpty = true;
      else if (bi < k && run === clue[bi] && backward[pos + 1].has(enc(bi + 1, 0))) canEmpty = true;
      if (bi < k && run < clue[bi] && backward[pos + 1].has(enc(bi, run + 1))) canFilled = true;
      if (canEmpty && canFilled) break;
    }
    if (!canEmpty && !canFilled) return null;
    out[pos] = canEmpty && canFilled ? UNKNOWN : canFilled ? FILLED : EMPTY;
  }
  return out;
}

class BudgetOut extends Error {}

interface SolverState {
  grid: Int8Array; // h*w, row-major
  work: number;
  budget: number;
}

function getRow(st: SolverState, p: Puzzle, r: number): Int8Array {
  return st.grid.subarray(r * p.w, (r + 1) * p.w);
}

function getCol(st: SolverState, p: Puzzle, c: number): Int8Array {
  const col = new Int8Array(p.h);
  for (let r = 0; r < p.h; r++) col[r] = st.grid[r * p.w + c];
  return col;
}

function setCol(st: SolverState, p: Puzzle, c: number, col: Int8Array): void {
  for (let r = 0; r < p.h; r++) st.grid[r * p.w + c] = col[r];
}

// Propagate line constraints until fixpoint. Returns false on contradiction.
function propagate(st: SolverState, p: Puzzle): boolean {
  let changed = true;
  while (changed) {
    changed = false;
    for (let r = 0; r < p.h; r++) {
      st.work += p.w;
      if (st.work > st.budget) throw new BudgetOut();
      const row = getRow(st, p, r);
      const solved = solveLine(row, p.rowClues[r]);
      if (solved === null) return false;
      for (let c = 0; c < p.w; c++) {
        if (solved[c] !== row[c]) {
          row[c] = solved[c];
          changed = true;
        }
      }
    }
    for (let c = 0; c < p.w; c++) {
      st.work += p.h;
      if (st.work > st.budget) throw new BudgetOut();
      const col = getCol(st, p, c);
      const solved = solveLine(col, p.colClues[c]);
      if (solved === null) return false;
      let colChanged = false;
      for (let r = 0; r < p.h; r++) {
        if (solved[r] !== col[r]) colChanged = true;
      }
      if (colChanged) {
        setCol(st, p, c, solved);
        changed = true;
      }
    }
  }
  return true;
}

function countUnknowns(st: SolverState): number {
  let n = 0;
  for (let i = 0; i < st.grid.length; i++) if (st.grid[i] === UNKNOWN) n++;
  return n;
}

// Pick the unknown cell in the line with the fewest unknowns.
function pickCell(st: SolverState, p: Puzzle): number {
  let bestIdx = -1;
  let bestScore = Infinity;
  for (let r = 0; r < p.h; r++) {
    let unk = 0;
    let first = -1;
    for (let c = 0; c < p.w; c++) {
      if (st.grid[r * p.w + c] === UNKNOWN) {
        unk++;
        if (first < 0) first = r * p.w + c;
      }
    }
    if (unk > 0 && unk < bestScore) {
      bestScore = unk;
      bestIdx = first;
    }
  }
  for (let c = 0; c < p.w; c++) {
    let unk = 0;
    let first = -1;
    for (let r = 0; r < p.h; r++) {
      if (st.grid[r * p.w + c] === UNKNOWN) {
        unk++;
        if (first < 0) first = r * p.w + c;
      }
    }
    if (unk > 0 && unk < bestScore) {
      bestScore = unk;
      bestIdx = first;
    }
  }
  return bestIdx;
}

function search(st: SolverState, p: Puzzle): boolean {
  if (!propagate(st, p)) return false;
  if (countUnknowns(st) === 0) return true;
  const idx = pickCell(st, p);
  if (idx < 0) return true;
  const saved = new Int8Array(st.grid);
  for (const guess of [FILLED, EMPTY]) {
    st.grid.set(saved);
    st.grid[idx] = guess;
    if (search(st, p)) return true;
  }
  st.grid.set(saved);
  return false;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h).fill(UNKNOWN);
  const maxSide = Math.max(p.w, p.h);
  // Work budget in cell-visits; scaled so all 10 puzzles fit the 60s wall.
  const budget = maxSide <= 30 ? 400_000 : maxSide <= 50 ? 900_000 : 1_200_000;
  const st: SolverState = { grid, work: 0, budget };
  try {
    search(st, p);
  } catch (e) {
    if (!(e instanceof BudgetOut)) throw e;
  }
  // Any cell still unknown after budget/search failure: answer empty.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  for (let i = 1; i <= 10; i++) {
    const id = "i" + String(i).padStart(3, "0");
    const puzzlePath = join(inputDir, id, "puzzle.txt");
    if (!existsSync(puzzlePath)) continue;
    const p = loadPuzzle(puzzlePath);
    const grid = solvePuzzle(p);
    const rows: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let line = "";
      for (let c = 0; c < p.w; c++) line += grid[r * p.w + c] === FILLED ? "#" : ".";
      rows.push(line);
    }
    const outPath = join(outputDir, id);
    mkdirSync(outPath, { recursive: true });
    writeFileSync(join(outPath, "solution.txt"), rows.join("\n") + "\n");
  }
}

main();

import { Screen, clamp, ease, hash, march } from "./screen";

/** What a scene needs from the page around it. */
export interface Stage {
  screen: Screen;
  /** Show text in the scene's caption, and mark the matching lines of code. */
  say(text: string, step?: string): void;
  /** Pointer in screen pixels, or null. */
  pointer: { x: number; y: number } | null;
}
export interface Scene {
  /** Draw one frame. `t` counts seconds since the scene last restarted. */
  draw(t: number, dt: number): void;
  /** A tab was chosen, or replay was pressed. */
  restart?(mode: string): void;
  click?(x: number, y: number): void;
  resize?(): void;
  /** A time at which a still frame says the most, for reduced motion. */
  still: number;
}

// ---------------------------------------------------------------- hero
// Loose cells drift in, pass through the corpuscle, and come out as a grid.
export function hero(stage: Stage): Scene {
  const s = stage.screen;
  type Loose = { x: number; y: number; r: number; v: number; seed: number };
  let loose: Loose[] = [];
  let sent: { from: number; at: number; slot: number }[] = [];
  let filled: number[] = [];
  let clock = 0;
  let full = 0;
  let rush = 0;
  const lean = { x: 0, y: 0 };
  let cols = 0;
  let rows = 0;
  const size = 7;
  const layout = () => {
    const small = s.w < 300;
    const r = Math.min(s.h * 0.44, s.w * (small ? 0.2 : 0.17));
    return {
      cx: s.w * 0.47,
      cy: s.h / 2,
      r,
      gx: s.w * 0.47 + r + (small ? 12 : 34),
    };
  };
  const setup = () => {
    const { gx } = layout();
    cols = Math.max(3, Math.floor((s.w - gx - 4) / size));
    rows = Math.max(4, Math.floor((s.h * 0.72) / size));
    filled = new Array<number>(cols * rows).fill(-1);
    sent = [];
    full = 0;
    loose = Array.from({ length: s.w < 300 ? 22 : 46 }, (_, i) => ({
      x: hash(i) * s.w * 0.42,
      y: hash(i + 50) * s.h,
      r: 2.5 + hash(i + 90) * 4.5,
      v: 9 + hash(i + 20) * 15,
      seed: i,
    }));
  };
  setup();
  return {
    still: 6,
    resize: setup,
    click: () => (rush = 1),
    draw(t, dt) {
      const { cx, cy, r, gx } = layout();
      const p = stage.pointer;
      clock += dt;
      rush = Math.max(0, rush - dt * 0.5);
      lean.x += ((p ? (p.x - cx) / s.w : 0) - lean.x) * Math.min(1, dt * 4);
      lean.y += ((p ? (p.y - cy) / s.h : 0) - lean.y) * Math.min(1, dt * 4);
      for (let i = 0; i < 60; i++) {
        const twinkle =
          0.25 + 0.6 * hash(i + Math.floor(t * 1.5 + hash(i) * 9));
        s.dot(hash(i * 3.1) * s.w, hash(i * 7.7) * s.h, twinkle);
      }
      const top = (s.h - rows * size) / 2;
      const speed = 1 + rush * 5;
      for (const c of loose) {
        const pull = clamp((c.x - cx * 0.35) / (cx * 0.6));
        c.x += c.v * speed * (1 + pull * 1.6) * dt;
        const drift = Math.sin(t * 0.7 + c.seed * 2.4) * 5;
        const y = c.y + drift + (cy - c.y - drift) * ease(pull) * 0.75;
        const squash = 0.45 + 0.5 * Math.abs(Math.sin(t * 0.6 + c.seed));
        if (hash(c.seed + 7) > 0.72) s.cell(c.x, y, c.r, squash, 0, 0.8);
        else s.cell(c.x, y, c.r, squash, 0.85);
        if (c.x > cx - r * 0.3) {
          c.x = -8 - hash(c.seed + t) * 40;
          c.y = hash(c.seed + t * 3) * s.h;
          // Each cell carries a few elements. They leave in memory order.
          for (let k = 0; k < 3; k++) {
            const slot = filled.findIndex(v => v < 0);
            if (slot < 0) break;
            filled[slot] = clock + 0.2 + k * 0.07 + 0.9;
            sent.push({
              from: cy + (hash(c.seed + k) - 0.5) * r,
              at: clock + 0.2 + k * 0.07,
              slot,
            });
          }
        }
      }
      // The grid. Slots fill in order, then the whole result lights up and clears.
      const done = filled.every(v => v >= 0 && v < clock);
      full = done ? full + dt : 0;
      const wave = full * 60;
      for (let i = 0; i < filled.length; i++) {
        const x = gx + (i % cols) * size;
        const y = top + Math.floor(i / cols) * size;
        s.dot(x + size / 2 - 1, y + size / 2 - 1, 0.55);
        if (filled[i] < 0 || filled[i] > clock) continue;
        const age = clock - filled[i];
        const lit = Math.exp(-age * 3);
        const sweep = done
          ? Math.exp(-(((i % cols) + Math.floor(i / cols) - wave) ** 2) / 8)
          : 0;
        const shade = 0.42 + 0.35 * hash(i * 1.7);
        const gone = clamp(1 - (full - 1.6) * 1.6);
        s.rect(x, y, size - 1, size - 1, (lit + sweep) * gone, shade * gone);
      }
      if (full > 2.4) empty();
      for (const m of sent) {
        const f = clamp((clock - m.at) / 0.9);
        if (f <= 0 || f >= 1) continue;
        const e = ease(f);
        const tx = gx + (m.slot % cols) * size + 3;
        const ty = top + Math.floor(m.slot / cols) * size + 3;
        const x = cx + r * 0.6 + (tx - cx - r * 0.6) * e;
        const y = m.from + (ty - m.from) * e;
        s.rect(x - 2, y - 2, 4, 4, 1);
        s.streak(x - 14 * (1 - f) - 4, x - 2, y, t, 0.1, 0.8);
      }
      sent = sent.filter(m => clock < m.at + 1);
      // Clear the space the big cell covers, then draw it with its processing elements lit.
      const tilt = 1.02 + 0.16 * Math.sin(t * 0.5) + lean.y * 0.9;
      const spin = 0.32 + 0.12 * Math.sin(t * 0.37) + lean.x * 0.9;
      march(r, tilt, spin, (i, j, { light, shine, u, v }) => {
        const x = Math.round(cx + i);
        const y = Math.round(cy + j);
        if (x < 0 || y < 0 || x >= s.w || y >= s.h) return;
        const at = y * s.w + x;
        const a = Math.floor((u + 0.5) * 8);
        const b = Math.floor((v + 0.5) * 8);
        const inside =
          a >= 0 && b >= 0 && a < 8 && b < 8 && u * u + v * v < 0.27;
        const edge =
          inside && ((u + 0.5) * 8 - a < 0.17 || (v + 0.5) * 8 - b < 0.17);
        const beat =
          inside && !edge
            ? Math.max(0, Math.sin(t * 2.6 - (a + b) * 0.55)) ** 6
            : 0;
        s.white[at] = shine * 1.4 + beat * 1.1;
        s.red[at] = edge ? light * 0.25 : light * 0.95 + shine;
      });
    },
  };
  function empty() {
    filled.fill(-1);
    full = 0;
  }
}

// ---------------------------------------------------------------- transpose
// Every block stages one 32 x 32 tile in shared memory and writes it out flipped.
export function transpose(stage: Stage): Scene {
  const s = stage.screen;
  const [R, C] = [4, 6];
  let T = 16;
  let picture = new Float32Array(0);
  let order: number[] = [];
  let begun = -1;
  let single = false;
  const slow = 2.6;
  const setup = () => {
    T = s.w < 300 ? 8 : s.w < 400 ? 16 : 20;
    picture = new Float32Array(R * T * C * T);
    const [w, h] = [C * T, R * T];
    // Something plainly not symmetric: a cell in one corner and a word along the bottom.
    march(h * 0.36, 0.9, 0.5, (i, j, { light, shine }) => {
      const x = Math.round(w * 0.3 + i);
      const y = Math.round(h * 0.4 + j);
      if (x >= 0 && y >= 0 && x < w && y < h)
        picture[y * w + x] = light * 0.8 + shine;
    });
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d", { willReadFrequently: true })!;
    g.font = `${Math.round(h * 0.42)}px Anton, Impact, sans-serif`;
    g.fillStyle = "#fff";
    g.textBaseline = "bottom";
    g.textAlign = "right";
    g.fillText("GPU", w - 2, h);
    const data = g.getImageData(0, 0, w, h).data;
    for (let i = 0; i < w * h; i++) {
      if (data[i * 4 + 3] > 110) picture[i] = 1;
      picture[i] += 0.05;
    }
    order = Array.from({ length: R * C }, (_, i) => i);
    begun = -1;
    single = false;
  };
  setup();
  // The first three tiles take their time. The rest launch together, as on a real GPU.
  const starts = (i: number) =>
    single ? i * slow : i < 2 ? i * slow : 2 * slow + (i - 2) * 0.11;
  const lasts = (i: number) => (single || i < 2 ? slow : 1.3);
  return {
    still: 60,
    resize: setup,
    restart: setup,
    click(x, y) {
      const { sx, sy } = place();
      const c = Math.floor((x - sx) / T);
      const r = Math.floor((y - sy) / T);
      if (c < 0 || r < 0 || c >= C || r >= R) return;
      order = [r * C + c];
      single = true;
      begun = -1;
    },
    draw(t) {
      if (begun < 0) begun = t > 50 ? 0 : t;
      const now = t - begun;
      const { sx, sy, mx, my, M, dx, dy } = place();
      const [w, h] = [C * T, R * T];
      const end = starts(order.length - 1) + lasts(order.length - 1);
      // 0 waiting, up to 1 loading, up to 2 writing.
      const phase = new Map<number, number>();
      order.forEach((tile, i) =>
        phase.set(tile, clamp((now - starts(i)) / lasts(i)) * 2.2)
      );
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const tile = Math.floor(y / T) * C + Math.floor(x / T);
          const f = phase.get(tile) ?? (single ? 9 : 0);
          const v = picture[y * w + x];
          const line = Math.floor((y % T) / (T / 4)) / 4;
          const taken = f > 0 && f < 2.2 && f > line;
          s.dot(
            sx + x,
            sy + y,
            taken ? v * 0.3 : v * 0.85,
            taken ? v * 0.8 : 0
          );
          const col = Math.floor((x % T) / (T / 4)) / 4;
          if (f > 1.2 + col) {
            const fresh = clamp(1 - (f - 1.2 - col) * 2);
            s.dot(
              dx + y,
              dy + x,
              f >= 2.2 ? v * 0.85 : v,
              f < 2.2 ? v * 0.7 + fresh * 0.3 : 0
            );
          }
        }
      }
      for (let r = 0; r <= R; r++)
        for (let x = 0; x <= w; x += 2) {
          s.dot(sx + x, sy + r * T, 0.35);
          s.dot(dx + r * T, dy + x, 0.35);
        }
      for (let c = 0; c <= C; c++)
        for (let y = 0; y <= h; y += 2) {
          s.dot(sx + c * T, sy + y, 0.35);
          s.dot(dx + y, dy + c * T, 0.35);
        }
      // The tile in the spotlight, enlarged.
      let show = order.findIndex((_, i) => now < starts(i) + lasts(i));
      if (show < 0) show = order.length - 1;
      const tile = order[show];
      const f = phase.get(tile) ?? 0;
      const [r, c] = [Math.floor(tile / C), tile % C];
      const zoom = M / T;
      s.corners(mx - 3, my - 3, M + 6, M + 6, 0.9);
      const turned = ease((f - 0.95) / 0.25);
      for (let y = 0; y < M; y++) {
        for (let x = 0; x < M; x++) {
          const a = Math.floor(y / zoom);
          const b = Math.floor(x / zoom);
          if (f < Math.floor(a / (T / 4)) / 4 + 0.05) continue;
          const v = picture[(r * T + a) * w + c * T + b];
          const flash = f > 0.95 && f < 1.2 ? 0.5 : 0;
          s.dot(
            mx + x,
            my + y,
            v * (1 - 0.6 * turned) + flash * v,
            v * turned * 0.9
          );
        }
      }
      if (f > 0 && f < 1) {
        const y = sy + r * T + T / 2;
        s.streak(sx + (c + 1) * T, mx - 4, y, t, 0.8);
        s.corners(sx + c * T - 1, sy + r * T - 1, T + 3, T + 3, 1);
      } else if (f > 1.2 && f < 2.2) {
        s.streak(mx + M + 4, dx + r * T, dy + c * T + T / 2, t, 0.2, 1);
        s.corners(dx + r * T - 1, dy + c * T - 1, T + 3, T + 3, 0, 1.2);
      }
      const at = `block (${c}, ${r})`;
      if (now >= end)
        stage.say("every element moved once. b[col, row] = a[row, col].", "");
      else if (show >= 2 && !single)
        stage.say("the other blocks run at the same time.", "store");
      else if (f < 0.95)
        stage.say(`${at} reads its tile along the rows.`, "load");
      else if (f < 1.2)
        stage.say(
          "barrier. every thread waits until the tile is complete.",
          "barrier"
        );
      else
        stage.say(
          `${at} reads the same memory by column, and writes rows.`,
          "store"
        );
      if (now > end + 4 && t < 50) setup();
    },
  };
  function place() {
    const M = T * 4;
    const total = C * T + M + R * T;
    const gap = Math.max(6, (s.w - total - 4) / 2);
    const mid = s.h / 2;
    return {
      M,
      sx: 2,
      sy: mid - (R * T) / 2,
      mx: 2 + C * T + gap,
      my: mid - M / 2,
      dx: 2 + C * T + gap * 2 + M - 2,
      dy: mid - (C * T) / 2,
    };
  }
}

// ---------------------------------------------------------------- gemm
// c = a * b, one step of k at a time. a holds Walsh functions and b the matching
// transform of a picture, so the partial sums are real products that sharpen into it.
const ARCH = {
  ampere: {
    m: 64,
    n: 32,
    splitM: 4,
    splitN: 2,
    text: "8 warps, 64 × 64 each. mma.sync multiplies register fragments, and cp.async keeps the next tiles in flight.",
  },
  hopper: {
    m: 32,
    n: 64,
    splitM: 2,
    splitN: 1,
    text: "2 warpgroups, 64 × 256 each. wgmma reads shared memory directly, and TMA fills it.",
  },
  blackwell: {
    m: 128,
    n: 64,
    splitM: 2,
    splitN: 1,
    text: "2 blocks, 256 × 256 each. one thread issues tcgen05 for both, and tensor memory holds the sums.",
  },
};
const walsh = (n: number) => {
  // Hadamard rows, sorted by how often they change sign.
  const rows = Array.from({ length: n }, (_, k) =>
    Array.from({ length: n }, (_, i) => {
      let bits = i & k;
      let odd = 0;
      while (bits) {
        odd ^= bits & 1;
        bits >>= 1;
      }
      return odd ? -1 : 1;
    })
  );
  const turns = (r: number[]) =>
    r.reduce((n, v, i) => n + (i && v !== r[i - 1] ? 1 : 0), 0);
  return rows.sort((a, b) => turns(a) - turns(b));
};
export function gemm(stage: Stage): Scene {
  const s = stage.screen;
  let arch: keyof typeof ARCH = "ampere";
  let a: number[][] = [];
  let b: Float32Array[] = [];
  let sum = new Float32Array(0);
  let done = 0;
  let begun = 0;
  let zoom = 1;
  const setup = (mode: string) => {
    if (mode in ARCH) arch = mode as keyof typeof ARCH;
    // A product twice as wide as the block, scaled so every generation fits.
    const { m, n } = ARCH[arch];
    zoom = Math.max(1, Math.floor(Math.min((s.h - 34) / m, (s.w * 0.4) / n)));
    const picture = new Float32Array(m * n);
    const small = Math.min(m, n);
    const blobs =
      m > n
        ? [
            [0.5, 0.27],
            [0.5, 0.74],
          ]
        : n > m
          ? [
              [0.27, 0.5],
              [0.74, 0.5],
            ]
          : [[0.5, 0.5]];
    blobs.forEach(([fx, fy], i) =>
      march(
        small * 0.45,
        0.85 + i * 0.35,
        0.5 - i * 0.9,
        (x, y, { light, shine }) => {
          const px = Math.round(fx * n + x);
          const py = Math.round(fy * m + y);
          if (px >= 0 && py >= 0 && px < n && py < m)
            picture[py * n + px] = light + shine;
        }
      )
    );
    a = walsh(m);
    b = a.map(row => {
      const out = new Float32Array(n);
      for (let i = 0; i < m; i++)
        for (let j = 0; j < n; j++) out[j] += (row[i] * picture[i * n + j]) / m;
      return out;
    });
    sum = new Float32Array(m * n);
    done = 0;
    begun = -1;
  };
  setup("ampere");
  return {
    still: 60,
    resize: () => setup(arch),
    restart: setup,
    draw(t) {
      if (begun < 0) begun = t > 50 ? 0 : t;
      const { m, n, splitM, splitN, text } = ARCH[arch];
      const now = t - begun - 0.4;
      // Start slowly enough to follow, then speed up.
      const k = clamp(now * 3 + Math.max(0, now - 1.5) ** 2 * (m / 26), 0, m);
      while (done < Math.floor(k)) {
        for (let i = 0; i < m; i++)
          for (let j = 0; j < n; j++) sum[i * n + j] += a[done][i] * b[done][j];
        done++;
      }
      const [W, H] = [n * zoom, m * zoom];
      const top = 24;
      const cx = Math.round(Math.min(s.w - W - 4, s.w * 0.56 - W / 4));
      const cy = top + Math.max(4, Math.round((s.h - top - H - 4) / 2));
      const live = done < m;
      const fraction = k - Math.floor(k);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const i = Math.floor(y / zoom);
          const j = Math.floor(x / zoom);
          const v = sum[i * n + j];
          const term = live ? a[done][i] * b[done][j] * m : 0;
          const flash = live ? Math.max(0, term) * 0.25 * (1 - fraction) : 0;
          s.dot(cx + x, cy + y, live ? flash : 0, v * 0.95 + 0.03);
        }
      }
      s.frame(cx - 2, cy - 2, W + 4, H + 4, 0.9);
      for (let i = 1; i < splitM; i++)
        for (let x = 0; x < W; x += 3)
          s.dot(cx + x, cy + (H * i) / splitM, 0.9);
      for (let j = 1; j < splitN; j++)
        for (let y = 0; y < H; y += 3)
          s.dot(cx + (W * j) / splitN, cy + y, 0.9);
      // Columns of a arrive from the left. The one being used touches c.
      const bar = 3;
      for (let x = 1; x < cx - 4; x++) {
        const column = Math.floor(k + (cx - 6 - x) / bar);
        if (column < done || column >= m) continue;
        const fade = clamp(x / 60) * (column === done ? 1.2 : 0.62);
        if ((x + Math.floor(k * bar)) % bar === 0) continue;
        for (let y = 0; y < H; y++)
          if (a[column][Math.floor(y / zoom)] > 0) s.dot(x, cy + y, fade);
      }
      // Rows of b arrive from above.
      for (let y = 0; y < cy - 4; y++) {
        const row = Math.floor(k + (cy - 6 - y) / bar);
        if (row < done || row >= m) continue;
        if ((y + Math.floor(k * bar)) % bar === 0) continue;
        const gain = row === done ? 1.2 : 0.7;
        for (let x = 0; x < W; x++)
          s.dot(
            cx + x,
            y,
            Math.abs(b[row][Math.floor(x / zoom)]) * m ** 0.5 * gain + 0.08
          );
      }
      stage.say(`k = ${done} of ${m}. ${text}`, arch);
      if (now > 1.5 + Math.sqrt(26) + 5 && t < 50) setup(arch);
    },
  };
}

// ---------------------------------------------------------------- pipeline
// Copies overlap, multiplies do not. A stage can only be refilled once it was read.
export function pipeline(stage: Stage): Scene {
  const s = stage.screen;
  const LATENCY = 2.6;
  const TILES = 12;
  let stages = 2;
  let plan: {
    slot: number;
    copy: number;
    ready: number;
    start: number;
    end: number;
  }[] = [];
  const schedule = (n: number) => {
    const out: typeof plan = [];
    for (let i = 0; i < TILES; i++) {
      const copy = i < n ? 0 : out[i - n].end;
      const ready = copy + LATENCY;
      const start = Math.max(ready, i ? out[i - 1].end : 0);
      out.push({ slot: i % n, copy, ready, start, end: start + 1 });
    }
    return out;
  };
  const longest = schedule(2)[TILES - 1].end;
  const setup = (mode: string) => {
    stages = Number(mode) || stages;
    plan = schedule(stages);
  };
  setup("2");
  return {
    still: 60,
    restart: setup,
    draw(t) {
      const now = t * 2.6;
      const unit = (s.w - 8) / longest;
      const at = (v: number) => 4 + v * unit;
      const end = plan[TILES - 1].end;
      const gap = s.h / 5;
      const y = (slot: number) => Math.round(gap * (slot + 0.75));
      const lane = Math.round(s.h - gap * 0.55);
      for (let i = 0; i < stages; i++)
        for (let x = 4; x < s.w - 4; x += 4) s.dot(x, y(i), 0.3);
      s.rect(4, lane + 6, s.w - 8, 1, 0.35);
      let busy = 0;
      for (const p of plan) {
        const row = y(p.slot);
        const copied = Math.min(now, p.ready);
        if (copied > p.copy) {
          s.streak(at(p.copy) + 1, at(copied), row, t, 0, 0.85);
          if (now < p.ready) s.glow(at(copied), row, 7, 0.2, 1.3);
        }
        const read = Math.min(now, p.end);
        if (read > p.start) {
          s.rect(at(p.start) + 1, row - 3, (read - p.start) * unit - 1, 7, 0.8);
          s.rect(at(p.start) + 1, lane - 4, (read - p.start) * unit - 1, 9, 1);
          busy += read - p.start;
          if (now < p.end) {
            s.glow(at(read), row, 8, 1.2);
            s.glow(at(read), lane, 12, 1.4);
            s.line(at(read), row + 4, at(read), lane - 5, 0.35);
          }
        }
      }
      // Time with nothing to multiply.
      for (let i = 1; i < TILES; i++) {
        const from = plan[i - 1].end;
        const to = Math.min(now, plan[i].start);
        for (let x = at(from) + 1; x < at(to) - 1; x++)
          s.dot(x, lane + ((x | 0) % 3) - 1, 0, 0.75);
      }
      if (now > end)
        for (let j = 0; j < s.h; j += 2) s.dot(at(end) + 2, j, 0.6);
      const elapsed = Math.max(0.01, Math.min(now, end) - LATENCY);
      const share = Math.round((100 * busy) / Math.max(elapsed, busy));
      stage.say(
        now <= LATENCY
          ? "the first copies are on their way. nothing to multiply yet."
          : `multiplying ${share}% of the time after the first copy.` +
              (now > end
                ? stages === 4
                  ? " no gaps left to close."
                  : " each red gap is a wait for memory."
                : ""),
        String(stages)
      );
      if (now > end + 11 && t < 50) stage.say("", "again");
    },
  };
}

// ---------------------------------------------------------------- attention
// Blocks of rows sweep across the keys. Scores, softmax and output overlap, two tiles apart.
export function attention(stage: Stage): Scene {
  const s = stage.screen;
  const BLOCKS = 5;
  let causal = false;
  let T = 10;
  const ox = 2;
  const oy = 14;
  let H = 16;
  const setup = (mode: string) => {
    causal = mode === "causal";
    H = Math.floor((s.h - 20) / BLOCKS);
    T = Math.min(BLOCKS * 3, Math.floor((s.w - 60) / 16));
  };
  setup("full");
  return {
    still: 60,
    resize: () => setup(causal ? "causal" : "full"),
    restart: setup,
    draw(t) {
      const wide = Math.floor((s.w - (s.w < 300 ? 34 : 70)) / T);
      const W = T * wide;
      const rows = BLOCKS * H;
      const out = ox + W + (s.w < 300 ? 10 : 34);
      const OW = s.w - out - 3;
      const head = t * 2.4 - 0.5;
      let left = 0;
      for (let b = 0; b < BLOCKS; b++) {
        // Row r of the matrix sees columns up to r when causal.
        const sees = (y: number) => (causal ? ((b * H + y + 1) / rows) * W : W);
        const need = Math.ceil(sees(H - 1) / wide);
        left += Math.max(0, need + 2 - head);
        for (let y = 0; y < H - 2; y++) {
          const row = b * H + y;
          const limit = sees(y);
          for (let x = 0; x < W; x++) {
            const tile = x / wide;
            if (tile > head && tile >= Math.floor(head) + 1) break;
            const hidden = x > limit;
            const age = head - Math.floor(tile);
            // Nearby tokens, a few keys everyone reads, and noise.
            const near = Math.exp(-(((x / W - row / rows) * 9) ** 2));
            const key = hash(Math.floor(x / 2) * 3.3) > 0.9 ? 0.55 : 0;
            const noise = hash(
              Math.floor(x / 2) * 1.3 + Math.floor(row / 2) * 57.7
            );
            const p = clamp(near * 0.8 * (0.5 + noise) + key * noise * 1.4);
            if (hidden) {
              if (Math.floor(tile) < need && (x + row) % 6 === 0)
                s.dot(ox + x, oy + row, 0.22);
            } else if (age < 1) {
              if (tile - Math.floor(tile) < age)
                s.dot(ox + x, oy + row, 0, 0.35 + noise * 0.8);
            } else if (age < 2) {
              const f = age - 1;
              s.dot(ox + x, oy + row, p * f, (0.35 + noise * 0.8) * (1 - f));
            } else {
              s.dot(ox + x, oy + row, p * 0.95);
            }
          }
        }
        const front = Math.floor(head);
        if (front >= 0 && front < need) {
          s.corners(ox + front * wide - 1, oy + b * H - 1, wide + 1, H, 0, 1.3);
        }
        if (front >= 1 && front - 1 < need) {
          // Two warpgroups take turns, so the bracket alternates sides.
          const x = ox + (front - 1) * wide;
          s.rect(
            x,
            (front - 1) % 2 ? oy + b * H + H - 3 : oy + b * H - 1,
            wide - 1,
            2,
            1
          );
        }
        const mixing = front - 2;
        if (mixing >= 0 && mixing < need) {
          const y = oy + b * H + H / 2 - 1;
          const f = head - front;
          const from = ox + (mixing + 1) * wide;
          for (let i = 0; i < 9; i++) {
            const q = (f + i / 9) % 1;
            s.dot(
              from + (out - 3 - from) * q,
              y + Math.sin(i * 4 + q * 9) * 3,
              0.9
            );
          }
          s.glow(out, y, 8, 0.9);
        }
        const share = clamp((head - 2) / need);
        for (let y = 0; y < H - 2; y++) {
          for (let x = 0; x < OW; x++) {
            const v =
              0.5 +
              0.5 *
                Math.sin(
                  x * 0.42 + (b * H + y) * 0.23 + Math.sin(y * 0.6) * 1.2
                );
            const grain = hash(x * 1.9 + (b * H + y) * 31.1);
            if (grain < share)
              s.dot(
                out + x,
                oy + b * H + y,
                share >= 1 ? v * 0.15 : 0,
                v * 0.95 * (0.4 + 0.6 * share)
              );
          }
        }
        s.frame(out - 1, oy + b * H - 1, OW + 2, H, share >= 1 ? 0.8 : 0.3);
      }
      const f = Math.floor(head);
      if (left <= 0)
        stage.say(
          causal
            ? "done. the rows at the top finished first."
            : "done. scores, softmax and output shared the whole sweep.",
          ""
        );
      else if (f < 1)
        stage.say("tile 0: scores = q · kᵀ, into tensor memory.", "score");
      else if (f < 2)
        stage.say("tile 0: softmax, while tile 1 gets its scores.", "softmax");
      else
        stage.say(
          `tile ${f}: scores.  tile ${f - 1}: softmax.  tile ${f - 2}: o += p · v.`,
          "mix"
        );
      if (left <= 0 && head > T + 11 && t < 50) stage.say("", "again");
    },
  };
}

// ---------------------------------------------------------------- layout
// Sixteen elements, and the stride that places each in memory.
const LAYOUTS: Record<
  string,
  { text: string; at: (r: number, c: number) => number }
> = {
  row: { text: "stride (4, 1)", at: (r, c) => 4 * r + c },
  col: { text: "stride (1, 4)", at: (r, c) => r + 4 * c },
  tiled: {
    text: "2 × 2 tiles, stride ((8, 2), (4, 1))",
    at: (r, c) => 8 * (r >> 1) + 2 * (r & 1) + 4 * (c >> 1) + (c & 1),
  },
};
export function layout(stage: Stage): Scene {
  const s = stage.screen;
  let mode = "row";
  let from: number[] = [];
  let changed = -9;
  let clock = 0;
  const slots = () =>
    Array.from({ length: 16 }, (_, i) => LAYOUTS[mode].at(i >> 2, i & 3));
  from = slots();
  return {
    still: 1.7,
    restart(next) {
      const f = ease((clock - changed) / 0.8);
      const now = slots();
      from = from.map((v, i) => v + (now[i] - v) * f);
      if (next in LAYOUTS) mode = next;
      changed = clock;
    },
    draw(t, dt) {
      clock += dt;
      const size = Math.min(17, Math.floor(s.h / 7));
      const gx = Math.round(s.w / 2 - size * 2);
      const gy = 3;
      const step = Math.floor((s.w - 6) / 16);
      const tx = Math.round((s.w - step * 16) / 2);
      const ty = s.h - 20;
      const f = dt ? ease((clock - changed) / 0.8) : 1;
      const now = slots();
      let active = Math.floor(t * 1.6) % 16;
      const p = stage.pointer;
      if (p) {
        const c = Math.floor((p.x - gx) / size);
        const r = Math.floor((p.y - gy) / size);
        if (c >= 0 && c < 4 && r >= 0 && r < 4) active = r * 4 + c;
        else if (p.y > ty - 6)
          active = Math.max(
            0,
            now.indexOf(clamp(Math.floor((p.x - tx) / step), 0, 15))
          );
      }
      for (let i = 0; i < 16; i++) {
        const [r, c] = [i >> 2, i & 3];
        const on = i === active;
        const x = gx + c * size;
        const y = gy + r * size;
        const slot = tx + (from[i] + (now[i] - from[i]) * f) * step;
        const [x0, y0] = [x + size / 2 - 1, y + size / 2 - 1];
        const [x1, y1] = [slot + step / 2 - 1, ty];
        const n = 150;
        const flow = (t * 1.2 + i * 0.13) % 1;
        for (let k = 0; k <= n; k++) {
          const q = k / n;
          const u = 1 - q;
          const mid = gy + size * 4 + 8;
          const px =
            u ** 3 * x0 + 3 * u * u * q * x0 + 3 * u * q * q * x1 + q ** 3 * x1;
          const py =
            u ** 3 * y0 +
            3 * u * u * q * (mid + 6) +
            3 * u * q * q * mid +
            q ** 3 * y1;
          if (py < y + size - 1 && !on) continue;
          const pulse = Math.exp(-(((q - flow) * 14) ** 2));
          s.dot(px, py, on ? 0 : 0.1 + pulse * 0.4, on ? 1 + pulse : 0);
          if (on) s.dot(px + 1, py, 0, 0.8);
        }
        const shade = 0.12 + (i / 15) * 0.5;
        s.rect(x, y, size - 1, size - 1, on ? 0 : shade, on ? 1.1 : 0);
        s.rect(slot, ty, step - 1, 15, on ? 0 : shade, on ? 1.1 : 0);
        if (on) {
          s.glow(x1, ty + 7, 14, 0, 0.6);
          s.corners(x - 2, y - 2, size + 3, size + 3, 1.2);
          s.corners(slot - 2, ty - 2, step + 3, 19, 1.2);
        }
      }
      const [r, c] = [active >> 2, active & 3];
      stage.say(
        `(${r}, ${c}) → offset ${now[active]}.  ${LAYOUTS[mode].text}`,
        mode
      );
    },
  };
}

// ---------------------------------------------------------------- bar
// One result, as a stream that runs to its value.
export function bar(stage: Stage): Scene {
  const s = stage.screen;
  const share = Number(stage.screen.canvas.dataset.share);
  const ours = stage.screen.canvas.dataset.ours !== undefined;
  return {
    still: 9,
    draw(t) {
      const end = (s.w - 8) * share * ease(t / 0.9);
      const mid = (s.h - 1) / 2;
      for (let x = 0; x < end; x++) {
        const f = x / Math.max(1, end);
        for (let y = 0; y < s.h; y++) {
          const d =
            Math.abs(y - mid - Math.sin(x * 0.07 - t * 3) * 0.7) / (s.h * 0.42);
          const flow =
            0.55 +
            0.45 *
              Math.sin(x * 0.19 - t * 7 + Math.sin(y * 1.3 + x * 0.05) * 1.4);
          const v = clamp(1.15 - d * d) * (0.35 + 0.65 * f) * flow;
          s.dot(x, y, ours ? 0 : v * 0.75, ours ? v * 1.2 : 0);
        }
      }
      s.glow(end, mid, s.h * 0.75, 1.2, ours ? 0.9 : 0);
    },
  };
}

export const SCENES: Record<string, (stage: Stage) => Scene> = {
  hero,
  transpose,
  gemm,
  pipeline,
  attention,
  layout,
  bar,
};

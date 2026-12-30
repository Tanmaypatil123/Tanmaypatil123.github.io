// A tiny two-ink screen. Scenes add light to a white and a red buffer, and an
// ordered dither turns each buffer into on/off pixels, two CSS pixels wide.
const BAYER = (() => {
  let m = [0];
  for (let n = 1; n < 8; n *= 2) {
    const next = new Array<number>(4 * n * n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const v = 4 * m[y * n + x];
        next[y * 2 * n + x] = v;
        next[y * 2 * n + x + n] = v + 2;
        next[(y + n) * 2 * n + x] = v + 3;
        next[(y + n) * 2 * n + x + n] = v + 1;
      }
    }
    m = next;
  }
  return m.map(v => (v + 0.5) / 64);
})();

const abgr = (r: number, g: number, b: number) =>
  ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
const BONE = abgr(236, 233, 222);
const RED = abgr(220, 32, 58);
const HOT = abgr(255, 104, 122);

export const PX = 2;
export const clamp = (v: number, lo = 0, hi = 1) =>
  v < lo ? lo : v > hi ? hi : v;
export const ease = (v: number) => {
  const t = clamp(v);
  return t * t * (3 - 2 * t);
};
export const hash = (n: number) => {
  const s = Math.sin(n * 127.1 + 11.7) * 43758.5453;
  return s - Math.floor(s);
};

export class Screen {
  w = 0;
  h = 0;
  white = new Float32Array(0);
  red = new Float32Array(0);
  private ctx: CanvasRenderingContext2D;
  private image!: ImageData;
  private out!: Uint32Array;

  constructor(readonly canvas: HTMLCanvasElement) {
    this.ctx = canvas.getContext("2d")!;
    this.fit();
  }

  /** Match the canvas's CSS size. Returns whether it changed. */
  fit() {
    const w = Math.max(1, Math.floor(this.canvas.clientWidth / PX));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight / PX));
    if (w === this.w && h === this.h) return false;
    this.w = this.canvas.width = w;
    this.h = this.canvas.height = h;
    this.white = new Float32Array(w * h);
    this.red = new Float32Array(w * h);
    this.image = this.ctx.createImageData(w, h);
    this.out = new Uint32Array(this.image.data.buffer);
    return true;
  }

  clear() {
    this.white.fill(0);
    this.red.fill(0);
  }

  dot(x: number, y: number, white: number, red = 0) {
    const i = x | 0;
    const j = y | 0;
    if (x < 0 || y < 0 || i >= this.w || j >= this.h) return;
    this.white[j * this.w + i] += white;
    this.red[j * this.w + i] += red;
  }

  rect(x: number, y: number, w: number, h: number, white: number, red = 0) {
    const x0 = Math.max(0, Math.round(x));
    const y0 = Math.max(0, Math.round(y));
    const x1 = Math.min(this.w, Math.round(x + w));
    const y1 = Math.min(this.h, Math.round(y + h));
    for (let j = y0; j < y1; j++) {
      for (let i = x0; i < x1; i++) {
        this.white[j * this.w + i] += white;
        this.red[j * this.w + i] += red;
      }
    }
  }

  frame(x: number, y: number, w: number, h: number, white: number, red = 0) {
    this.rect(x, y, w, 1, white, red);
    this.rect(x, y + h - 1, w, 1, white, red);
    this.rect(x, y + 1, 1, h - 2, white, red);
    this.rect(x + w - 1, y + 1, 1, h - 2, white, red);
  }

  /** Four corner brackets around a box. */
  corners(x: number, y: number, w: number, h: number, white: number, red = 0) {
    const n = Math.min(5, w / 3, h / 3);
    for (const [cx, sx] of [
      [x, 0],
      [x + w - 1, 1 - n],
    ]) {
      for (const [cy, sy] of [
        [y, 0],
        [y + h - 1, 1 - n],
      ]) {
        this.rect(cx + sx, cy, n, 1, white, red);
        this.rect(cx, cy + sy, 1, n, white, red);
      }
    }
  }

  line(x0: number, y0: number, x1: number, y1: number, white: number, red = 0) {
    const n = Math.max(
      1,
      Math.ceil(Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0)))
    );
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      this.dot(
        Math.round(x0 + (x1 - x0) * t),
        Math.round(y0 + (y1 - y0) * t),
        white,
        red
      );
    }
  }

  glow(x: number, y: number, r: number, white: number, red = 0) {
    for (
      let j = Math.max(0, Math.floor(y - r));
      j < Math.min(this.h, y + r);
      j++
    ) {
      for (
        let i = Math.max(0, Math.floor(x - r));
        i < Math.min(this.w, x + r);
        i++
      ) {
        const d = Math.hypot(i - x, j - y) / r;
        if (d >= 1) continue;
        const f = (1 - d) * (1 - d);
        this.white[j * this.w + i] += white * f;
        this.red[j * this.w + i] += red * f;
      }
    }
  }

  /** A small biconcave cell: bright rim, dim dimple. */
  cell(
    x: number,
    y: number,
    r: number,
    squash: number,
    red: number,
    white = 0
  ) {
    const ry = Math.max(1, r * squash);
    for (let j = Math.floor(y - ry); j <= y + ry; j++) {
      for (let i = Math.floor(x - r); i <= x + r; i++) {
        const d = Math.hypot((i - x) / r, (j - y) / ry);
        if (d > 1) continue;
        const ring = 0.3 + 0.8 * Math.exp(-((d - 0.72) ** 2) / 0.05);
        const lit = 0.75 - 0.35 * ((j - y) / ry);
        this.dot(i, j, white * ring * lit, red * ring * lit * 1.3);
      }
    }
  }

  /** A horizontal streak of light that frays towards its tail. */
  streak(x0: number, x1: number, y: number, t: number, white: number, red = 0) {
    const n = x1 - x0;
    if (n < 1) return;
    for (let i = 0; i < n; i++) {
      const f = i / n;
      const wave = Math.sin(i * 0.11 - t * 5) * 0.6;
      const body = 0.3 + 0.7 * f;
      for (let k = -2; k <= 2; k++) {
        const fall = Math.exp(-((k - wave) ** 2) / 1.1) * body;
        this.dot(x0 + i, y + k, white * fall, red * fall);
      }
    }
  }

  present() {
    const { w, h, white, red, out } = this;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        const b = BAYER[(y & 7) * 8 + (x & 7)];
        out[i] =
          white[i] > b && white[i] >= red[i]
            ? BONE
            : red[i] > b
              ? red[i] > 1 + b
                ? HOT
                : RED
              : white[i] > b
                ? BONE
                : 0;
      }
    }
    this.ctx.putImageData(this.image, 0, 0);
  }
}

// Half the thickness of a red blood cell at distance r from its axis.
const half = (r: number) => {
  const q = r * r;
  return q >= 1 ? 0 : Math.sqrt(1 - q) * (0.1 + 0.78 * q - 0.42 * q * q);
};
const distance = (x: number, y: number, z: number) => {
  const r = Math.hypot(x, z);
  if (r >= 0.995) return Math.hypot(r - 0.97, y) - 0.02;
  return (Math.abs(y) - half(r)) * 0.62;
};

export type Shade = { light: number; shine: number; u: number; v: number };

/**
 * March a tilted cell and call `put` for each pixel it covers, with its light
 * and the point on the cell's own disc. The cell has a radius of `r` pixels.
 */
export function march(
  r: number,
  tilt: number,
  spin: number,
  put: (x: number, y: number, s: Shade) => void
) {
  const [ct, st] = [Math.cos(tilt), Math.sin(tilt)];
  const [cs, ss] = [Math.cos(spin), Math.sin(spin)];
  // View space to cell space: tilt about x, then roll about the view axis.
  const turn = (x: number, y: number, z: number) => {
    const rx = x * cs + y * ss;
    const ry = -x * ss + y * cs;
    return [rx, ry * ct - z * st, ry * st + z * ct] as const;
  };
  const [dx, dy, dz] = turn(0, 0, -1);
  const [lx, ly, lz] = turn(-0.45, 0.72, 0.53);
  const n = Math.ceil(r * 1.04);
  for (let j = -n; j <= n; j++) {
    for (let i = -n; i <= n; i++) {
      if (i * i + j * j > n * n) continue;
      const o = turn(i / r, -j / r, 1.2);
      let t = 0;
      let hit = false;
      for (let k = 0; k < 44 && t < 2.4; k++) {
        const d = distance(o[0] + dx * t, o[1] + dy * t, o[2] + dz * t);
        if (d < 0.006) {
          hit = true;
          break;
        }
        t += Math.max(d, 0.008);
      }
      if (!hit) continue;
      const [x, y, z] = [o[0] + dx * t, o[1] + dy * t, o[2] + dz * t];
      const e = 0.012;
      let nx = distance(x + e, y, z) - distance(x - e, y, z);
      let ny = distance(x, y + e, z) - distance(x, y - e, z);
      let nz = distance(x, y, z + e) - distance(x, y, z - e);
      const len = Math.hypot(nx, ny, nz) || 1;
      nx /= len;
      ny /= len;
      nz /= len;
      const lambert = Math.max(0, nx * lx + ny * ly + nz * lz);
      const facing = Math.max(0, -(nx * dx + ny * dy + nz * dz));
      // Halfway vector between the light and the eye.
      const [hx, hy, hz] = [lx - dx, ly - dy, lz - dz];
      const hl = Math.hypot(hx, hy, hz);
      const spec = Math.max(0, (nx * hx + ny * hy + nz * hz) / hl) ** 38;
      put(i, j, {
        // The dimple catches less light than the rim around it.
        light:
          (0.1 + 0.9 * lambert + 0.35 * (1 - facing) ** 3) *
          (0.38 + 0.62 * ease((Math.hypot(x, z) - 0.2) / 0.45)),
        shine: spec,
        u: x,
        v: z,
      });
    }
  }
}

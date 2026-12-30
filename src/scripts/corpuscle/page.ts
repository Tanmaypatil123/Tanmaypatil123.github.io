import { PX, Screen } from "./screen";
import { SCENES, type Scene, type Stage } from "./scenes";

const FRAME = 1 / 30;

/** Start one canvas. Returns a function that stops it. */
function run(canvas: HTMLCanvasElement, calm: boolean, signal: AbortSignal) {
  const demo = canvas.closest<HTMLElement>("[data-demo]");
  const caption = demo?.querySelector<HTMLElement>("[data-caption]");
  const code = [...(demo?.querySelectorAll<HTMLElement>("[data-step]") ?? [])];
  let start = 0;
  let last = 0;
  let visible = false;
  let frame = 0;
  let again = false;
  const stage: Stage = {
    screen: new Screen(canvas),
    pointer: null,
    say(text, step) {
      if (step === "again") {
        again = true;
        return;
      }
      if (caption && caption.textContent !== text) caption.textContent = text;
      for (const line of code)
        line.classList.toggle("on", line.dataset.step === step);
    },
  };
  const scene: Scene = SCENES[canvas.dataset.scene!](stage);
  const paint = (t: number, dt: number) => {
    stage.screen.clear();
    scene.draw(t, dt);
    stage.screen.present();
  };
  // With reduced motion, show one telling frame and change it only on request.
  const settle = () => {
    if (canvas.dataset.scene === "hero")
      for (let i = 0; i < 180; i++) scene.draw(i * FRAME, FRAME);
    paint(scene.still, 0);
  };
  const tick = (ms: number) => {
    if (!visible) return;
    frame = requestAnimationFrame(tick);
    const now = ms / 1000;
    if (!start) start = last = now;
    if (now - last < FRAME * 0.9) return;
    const dt = Math.min(now - last, 0.1);
    // Time spent off screen or stalled does not count.
    start += now - last - dt;
    last = now;
    paint(now - start, dt);
    if (again) {
      again = false;
      start = 0;
    }
  };
  const restart = (mode: string) => {
    scene.restart?.(mode);
    start = 0;
    if (calm) settle();
  };

  const seen = new IntersectionObserver(
    ([entry]) => {
      const was = visible;
      visible = entry.isIntersecting && !calm;
      if (visible && !was) {
        // Resume where it stopped.
        const elapsed = start ? last - start : 0;
        const now = performance.now() / 1000;
        if (start) {
          last = now;
          start = now - elapsed;
        }
        frame = requestAnimationFrame(tick);
      }
    },
    { rootMargin: "80px" }
  );
  seen.observe(canvas);
  const sized = new ResizeObserver(() => {
    if (!stage.screen.fit()) return;
    scene.resize?.();
    if (calm) settle();
  });
  sized.observe(canvas);
  if (calm) settle();

  const where = (e: PointerEvent) => {
    const box = canvas.getBoundingClientRect();
    return { x: (e.clientX - box.left) / PX, y: (e.clientY - box.top) / PX };
  };
  const track = (e: PointerEvent) => {
    stage.pointer = where(e);
    if (calm && canvas.dataset.scene === "layout") settle();
  };
  canvas.addEventListener("pointermove", track, { signal });
  canvas.addEventListener("pointerdown", track, { signal });
  canvas.addEventListener("pointerleave", () => (stage.pointer = null), {
    signal,
  });
  canvas.addEventListener(
    "click",
    e => {
      const p = where(e as PointerEvent);
      scene.click?.(p.x, p.y);
      if (calm) settle();
    },
    { signal }
  );

  // Bars live in tab panels and have no controls of their own.
  if (demo && canvas.dataset.scene !== "bar") {
    const tabs = [...demo.querySelectorAll<HTMLButtonElement>("[data-mode]")];
    const mode = () =>
      tabs.find(b => b.getAttribute("aria-pressed") === "true")?.dataset.mode ??
      "";
    for (const tab of tabs) {
      tab.addEventListener(
        "click",
        () => {
          for (const other of tabs)
            other.setAttribute("aria-pressed", String(other === tab));
          restart(tab.dataset.mode!);
        },
        { signal }
      );
    }
    demo
      .querySelector("[data-replay]")
      ?.addEventListener("click", () => restart(mode()), { signal });
  }
  return () => {
    visible = false;
    cancelAnimationFrame(frame);
    seen.disconnect();
    sized.disconnect();
  };
}

let stop: (() => void) | null = null;

function begin() {
  stop?.();
  stop = null;
  const root = document.querySelector<HTMLElement>("[data-corpuscle]");
  if (!root) return;
  const control = new AbortController();
  const { signal } = control;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const stops = [
    ...root.querySelectorAll<HTMLCanvasElement>("canvas[data-scene]"),
  ].map(c => run(c, calm, signal));

  // Tabs that switch panels.
  for (const list of root.querySelectorAll<HTMLElement>("[role=tablist]")) {
    const tabs = [...list.querySelectorAll<HTMLButtonElement>("[role=tab]")];
    const choose = (tab: HTMLButtonElement) => {
      for (const other of tabs) {
        const on = other === tab;
        other.setAttribute("aria-selected", String(on));
        other.tabIndex = on ? 0 : -1;
        document.getElementById(other.getAttribute("aria-controls")!)!.hidden =
          !on;
      }
    };
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => choose(tab), { signal });
      tab.addEventListener(
        "keydown",
        e => {
          const by =
            e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
          if (!by) return;
          const next = tabs[(i + by + tabs.length) % tabs.length];
          choose(next);
          next.focus();
        },
        { signal }
      );
    });
  }
  for (const button of root.querySelectorAll<HTMLButtonElement>(
    "[data-copy]"
  )) {
    button.addEventListener(
      "click",
      async () => {
        const label = button.querySelector("[data-label]")!;
        try {
          await navigator.clipboard.writeText(button.dataset.copy!);
          label.textContent = "copied";
        } catch {
          label.textContent = "select it";
        }
        setTimeout(() => (label.textContent = "copy"), 1600);
      },
      { signal }
    );
  }
  stop = () => {
    control.abort();
    for (const end of stops) end();
  };
}

document.addEventListener("astro:page-load", begin);
document.addEventListener("astro:before-swap", () => {
  stop?.();
  stop = null;
});

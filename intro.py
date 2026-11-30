"""
Project intro: a full-screen ASCII eye.

Storyboard:
  1. the eye opens and looks around;
  2. the camera slowly flies into the pupil -> a starry sky with a small pink planet;
  3. the planet grows and the pink gradually spreads over the whole screen;
  4. the intro fades out and reveals the application.

Skip the intro: Esc / Space / Enter / mouse click.
Run on its own: python intro.py
"""
import math
import random
import time

import numpy as np

# ---------------- timeline parameters (seconds) ----------------
FPS = 30
CELL_W, CELL_H = 10, 18
MAX_COLS, MAX_ROWS = 180, 54   # cap on the character grid (keeps the animation smooth)
COLOR_STEP = 10                # colors are quantized: far fewer cells change per frame
RAMP = np.array(list(" .,:;ijtfLCGO08@"))  # characters from dark to bright

T_ZOOM = 14.0   # the eye looks around, then the fly-in starts
T_FULL = 28.0   # fly-in finished: only the sky and a small pink planet
T_PINK = 42.0   # the pink has spread over the whole screen
T_END = 45.0    # end of the intro (a short calm pink hold)
ZMAX = 16.0     # maximum zoom of the fly-in
FADE_MS = 1400  # length of the final crossfade into the application
FADE_STEPS = 28


def smooth(x):
    """Smootherstep: 0 -> 1 with zero speed and acceleration at both ends."""
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * x * (x * (x * 6 - 15) + 10)


def smooth_arr(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class EyeRenderer:
    """Computes a frame (colors + characters) for a cols x rows grid. Independent of tkinter."""

    def __init__(self, cols, rows, width, height, seed=7):
        self.cols, self.rows = cols, rows
        cw, ch = width / cols, height / rows
        jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
        # normalized coordinates: vertical axis goes from -1 to 1
        self.NX = ((jj + 0.5) * cw - width / 2) / (height / 2)
        self.NY = ((ii + 0.5) * ch - height / 2) / (height / 2)
        self.DP = np.sqrt(self.NX ** 2 + self.NY ** 2)
        self.stars = self._make_stars(seed)
        self.reset()

    def reset(self):
        self.look = np.zeros(2)
        self.target = np.zeros(2)
        self.next_look = 1.0
        self.blink_start = -10.0
        self.next_blink = 2.5

    def _make_stars(self, seed):
        """Stars drawn as small crosses of characters."""
        rows, cols = self.rows, self.cols
        rng = np.random.default_rng(seed)
        stars = np.zeros((rows, cols))
        scale = cols * rows / (120 * 56)
        for _ in range(int(140 * scale)):
            r, c = rng.integers(0, rows), rng.integers(0, cols)
            length = rng.integers(0, 5)
            b = rng.uniform(0.5, 1.0)
            stars[r, c] = max(stars[r, c], b)
            for k in range(1, length + 1):
                for rr, cc in ((r, c - k * 2), (r, c + k * 2), (r - k, c), (r + k, c)):
                    if 0 <= rr < rows and 0 <= cc < cols:
                        stars[rr, cc] = max(stars[rr, cc], b * (1 - k / (length + 1)))
        for _ in range(int(250 * scale)):
            stars[rng.integers(0, rows), rng.integers(0, cols)] = rng.uniform(0.3, 0.8)
        return stars

    def render(self, t):
        NX, NY, DP = self.NX, self.NY, self.DP
        rows, cols = self.rows, self.cols

        # --- gaze and blinking ---
        if t < T_ZOOM:
            if t > self.next_look:
                self.target = np.array([random.uniform(-0.3, 0.3), random.uniform(-0.12, 0.12)])
                self.next_look = t + random.uniform(0.6, 2.0)
            if t > self.next_blink and t < T_ZOOM - 1:
                self.blink_start = t
                self.next_blink = t + random.uniform(2.0, 5.0)
        self.look += (self.target - self.look) * 0.18

        bt = t - self.blink_start
        blink = math.sin(bt / 0.25 * math.pi) if 0 <= bt < 0.25 else 0.0
        opening = min(1.0, t / 1.5)
        opening = opening * opening * (3 - 2 * opening)
        openness = max(0.02, opening * (1 - blink))

        # --- fly-in to the pupil (slow, with soft start and end) ---
        prog = float(np.clip((t - T_ZOOM) / (T_FULL - T_ZOOM), 0, 1))
        ease = smooth(prog)
        z = math.exp(ease * math.log(ZMAX))
        sk = 1 - 1 / z
        cx, cy = self.look
        PX = NX / z + cx * sk
        PY = NY / z + cy * sk

        # --- pink expansion ---
        pe = smooth((t - T_FULL) / (T_PINK - T_FULL))

        # --- eyelid shape ---
        a, h0 = 1.35, 0.5 * openness
        k = np.clip(1 - (PX / a) ** 2, 0, 1)
        up = -h0 * k
        lo = h0 * 0.8 * k
        inside = (np.abs(PX) < a) & (PY > up) & (PY < lo)

        # --- skin ---
        skin_shade = 0.55 + 0.45 * (1 - np.clip((PY + 1) / 2, 0, 1))
        img = np.zeros((rows, cols, 3))
        img[..., 0] = 205 * skin_shade
        img[..., 1] = 115 * skin_shade
        img[..., 2] = 70 * skin_shade

        # --- flat lower skin zone: no gradient or nearby-eye shading ---
        flat_zone = (PY > 0.05) & (~inside)
        img[flat_zone] = [205, 115, 70]
        dist_edge = np.minimum(np.abs(PY - up), np.abs(PY - lo))
        edge_dark = np.clip(dist_edge / 0.15, 0.35, 1)
        # Keep the skin/background clean: no dark shadow beneath or around the eye.

        # --- sclera ---
        shade_s = np.clip(1.0 - 0.45 * (np.abs(PX) / a) ** 2, 0, 1) * (0.7 + 0.3 * edge_dark)
        sclera = np.stack([240 * shade_s, 238 * shade_s, 235 * shade_s], axis=-1)

        # --- iris and pupil ---
        r_iris = 0.4
        dx, dy = PX - cx, PY - cy
        d = np.sqrt(dx ** 2 + dy ** 2)
        ang = np.arctan2(dy, dx)
        pupil_r = r_iris * (0.38 + 0.05 * math.sin(t * 1.3) * (1 - prog))
        streak = 0.78 + 0.22 * np.sin(ang * 22 + np.sin(ang * 5) * 2)
        f = np.clip(d / r_iris, 0, 1)
        iris = np.stack([
            (240 - 130 * f ** 2) * streak,
            (150 - 100 * f ** 2) * streak,
            (25 - 20 * f ** 2) * streak,
        ], axis=-1)
        iris = np.where((d > r_iris * 0.9)[..., None], iris * 0.5, iris)

        eye = np.where((d < r_iris)[..., None], iris, sclera)
        eye = np.where((d < pupil_r)[..., None], np.array([8, 6, 6]), eye)
        hx, hy = cx - r_iris * 0.3, cy - r_iris * 0.3
        hl = (PX - hx) ** 2 + (PY - hy) ** 2 < (r_iris * 0.13) ** 2
        eye[hl] = [255, 255, 255]
        eye *= (0.75 + 0.25 * edge_dark)[..., None]
        img = np.where(inside[..., None], eye, img)

        # --- darker, cleaner outline around both eyelids ---
        lid_outline = (
            ((np.abs(PY - up) < 0.025) | (np.abs(PY - lo) < 0.025))
            & (np.abs(PX) < a)
        )
        outline_color = np.array([48, 22, 18])
        img[lid_outline] = img[lid_outline] * 0.12 + outline_color * 0.88

        # --- space inside the pupil: stars + a small pink planet ---
        stars_on = smooth((prog - 0.2) / 0.55)          # the sky appears gradually
        stars_on *= 1.0 - smooth((pe - 0.35) / 0.55)    # ...and is covered by the pink at the very end
        space = (self.stars * stars_on)[..., None] * 255 * np.ones(3)

        appear = smooth((prog - 0.25) / 0.6)            # planet fades in slowly
        R = 0.05 + 0.2 * ease + 3.6 * pe                # small at first, then spreads over the screen
        # sharper edge, narrow glow: super-Gaussian disc instead of a wide soft gradient
        g = np.exp(-(DP / R) ** 4 * 1.2) * appear
        halo = np.exp(-(DP / (R * 1.6)) ** 2) * 0.28 * appear
        core = np.exp(-(DP / (R * 0.5)) ** 2) * 0.8 * (1 - 0.6 * pe) * appear
        shade = 0.7 + 0.3 * np.clip(1 - (DP / R) ** 2, 0, 1)     # sphere-like shading
        planet = np.stack([
            245 * g * shade + 255 * core + 230 * halo,
            30 * g * shade + 230 * core + 25 * halo,
            100 * g * shade + 240 * core + 95 * halo,
        ], axis=-1)
        cover = np.clip(g + halo, 0, 1)[..., None]
        space = np.maximum(space * (1 - cover * 0.9), planet)

        # --- gentle final pink wash over the whole screen ---
        wash = smooth((pe - 0.4) / 0.6)
        if wash > 0:
            glow = 0.82 + 0.18 * np.exp(-(DP / 1.4) ** 2)
            pink = np.stack([245 * glow, 45 * glow, 110 * glow], axis=-1)
            space = space * (1 - wash) + pink * wash

        # --- soft pupil edge: the sky is blended in instead of cut in ---
        m = np.clip((pupil_r - d) / (0.18 * pupil_r), 0, 1)
        m = smooth_arr(m)
        m = np.maximum(m, smooth((prog - 0.9) / 0.1))    # at the end the sky takes the whole screen
        m = m * smooth(prog / 0.12)                      # no pop when the fly-in begins
        img = img * (1 - m[..., None]) + space * m[..., None]

        img = np.clip(img, 0, 255).astype(np.uint8)
        img = (img // COLOR_STEP) * COLOR_STEP           # fewer color changes -> smoother redraw
        lum = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]) / 255.0
        idx = np.clip((lum ** 0.8 * (len(RAMP) - 1)).astype(int), 0, len(RAMP) - 1)
        return img, idx


def play_intro(master=None, on_reveal=None, on_done=None):
    """Plays the intro as a full-screen window.

    * master=None  - standalone mode: opens its own window and blocks until it closes.
    * master=<Tk>  - overlay mode: the intro covers the screen while the application stays hidden.
      When the intro ends, `on_reveal()` shows the application underneath and the intro fades out
      smoothly, revealing it (non-blocking, runs in the master's main loop).

    Returns True if the intro could be shown, False if graphics are unavailable."""
    try:
        import tkinter as tk
        owns_root = master is None
        win = tk.Tk() if owns_root else tk.Toplevel(master)
    except Exception as exc:  # no tkinter or no screen (server, SSH)
        print(f"[intro skipped: {exc}]")
        return False

    win.configure(bg="black", cursor="none")
    win.attributes("-fullscreen", True)
    try:
        win.attributes("-topmost", True)
    except tk.TclError:
        pass
    win.update_idletasks()
    W, H = win.winfo_screenwidth(), win.winfo_screenheight()
    cell_w = max(CELL_W, -(-W // MAX_COLS))
    cell_h = max(CELL_H, -(-H // MAX_ROWS))
    cols, rows = W // cell_w, H // cell_h
    cw, ch = W / cols, H / rows

    cv = tk.Canvas(win, width=W, height=H, bg="black", highlightthickness=0)
    cv.pack(fill="both", expand=True)
    font = ("Courier New", max(6, int(ch * 0.75)), "bold")
    items = [[cv.create_text((c + 0.5) * cw, (r + 0.5) * ch, text=" ", fill="#000000",
                             font=font, anchor="center") for c in range(cols)] for r in range(rows)]
    prev_code = np.full((rows, cols), -1, dtype=np.int64)
    prev_idx = np.full((rows, cols), -1, dtype=np.int64)

    eye = EyeRenderer(cols, rows, W, H)
    t0 = time.perf_counter()
    state = {"phase": "play", "revealed": False}   # play -> fade -> closed
    interval = 1.0 / FPS

    def reveal():
        if not state["revealed"]:
            state["revealed"] = True
            if on_reveal:
                on_reveal()

    def finish():
        if state["phase"] == "closed":
            return
        state["phase"] = "closed"
        reveal()
        win.destroy()
        if not owns_root:
            try:
                master.focus_force()
            except Exception:
                pass
        if on_done:
            on_done()

    def fade(step=0):
        if state["phase"] == "closed":
            return
        try:
            win.attributes("-alpha", max(0.0, 1.0 - step / FADE_STEPS))
        except tk.TclError:   # transparency not supported -> just close
            finish()
            return
        if step >= FADE_STEPS:
            finish()
        else:
            win.after(max(1, FADE_MS // FADE_STEPS), fade, step + 1)

    def start_fade(_event=None):
        if state["phase"] != "play":
            return
        state["phase"] = "fade"
        if owns_root:
            finish()          # standalone mode: nothing to reveal, close at once
            return
        reveal()              # show the application under the intro first...
        win.after(150, fade)  # ...give it a moment to draw, then fade the intro out

    for key in ("<Escape>", "<space>", "<Return>", "<Button-1>"):
        win.bind(key, start_fade)
    win.focus_force()

    def tick():
        if state["phase"] != "play":
            return
        frame_start = time.perf_counter()
        t = frame_start - t0
        if t > T_END:
            start_fade()
            return
        img, idx = eye.render(t)
        code = (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
        new_char = idx != prev_idx
        new_color = (code != prev_code) & ~new_char
        for r, c in zip(*np.nonzero(new_char)):    # character (and maybe color) changed
            cv.itemconfig(items[r][c], text=RAMP[idx[r, c]], fill=f"#{code[r, c]:06x}")
        for r, c in zip(*np.nonzero(new_color)):   # only the color changed: cheaper update
            cv.itemconfig(items[r][c], fill=f"#{code[r, c]:06x}")
        prev_code[:] = code
        prev_idx[:] = idx
        spent = time.perf_counter() - frame_start
        win.after(max(1, int((interval - spent) * 1000)), tick)

    tick()
    if owns_root:
        win.mainloop()
    return True


if __name__ == "__main__":
    play_intro()


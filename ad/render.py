"""Frame renderer for the wired-earbuds ad.

Usage:  python3 render.py <variant> <aspect> <text>
        variant: full | short      aspect: 9x16 | 4x5 | 1x1     text: text | clean
"""
import numpy as np, subprocess, os, sys, math, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FPS = 30
HERE = os.path.dirname(os.path.abspath(__file__))
FF = imageio_ffmpeg.get_ffmpeg_exe()

CYAN, WHITE, INK = (0, 229, 255), (255, 255, 255), (14, 16, 18)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

ASPECTS = {"9x16": (1080, 1920), "4x5": (1080, 1350), "1x1": (1080, 1080)}

# ---------------------------------------------------------------- variants
VARIANTS = {
    "full": dict(
        dur=27.80, drop=16.88, scenes=[0.00, 3.55, 8.15, 16.88, 22.60],
        hook=(0.62, 3.42),
        s2=[("BLUETOOTH|SQUISHES|YOUR AUDIO", 3.85, 6.02, "LOSSY  ·  COMPRESSED", 0),
            ("WIRED|DOESN'T.", 6.10, 8.08, "PURE  ·  UNCOMPRESSED", 1)],
        feats=[("UNCOMPRESSED SOUND", "NOTHING THROWN AWAY", 8.42, 10.70),
               ("ZERO LAG", "INSTANT RESPONSE", 10.70, 12.55),
               ("PRICE OF A COFFEE", "SERIOUSLY CHEAP", 12.55, 14.62),
               ("SILVER BODY.", "SERIOUS DRIVERS", 14.62, 16.84)],
        s4a=("CHEAP WIRELESS|SOUNDS CHEAP.", 17.20, 19.72),
        s4b=(19.80, 22.48), cta=(22.95, 27.70),
    ),
    "short": dict(
        dur=17.90, drop=10.16, scenes=[0.00, 2.82, 6.10, 10.16, 14.45],
        hook=(0.38, 2.78),
        s2=[("BLUETOOTH|COMPRESSES.", 2.92, 4.52, "LOSSY", 0),
            ("WIRED|DOESN'T.", 4.60, 6.05, "UNCOMPRESSED", 1)],
        feats=[("UNCOMPRESSED", "NOTHING THROWN AWAY", 6.28, 7.58),
               ("ZERO LAG", "INSTANT RESPONSE", 7.58, 8.80),
               ("PRICE OF A COFFEE", "SERIOUSLY CHEAP", 8.80, 10.12)],
        s4a=("CHEAP BUDS|SOUND CHEAP.", 10.34, 12.12),
        s4b=(12.18, 14.30), cta=(14.62, 17.78),
    ),
}


class Renderer:
    def __init__(self, variant, aspect, show_text=True):
        self.V = VARIANTS[variant]
        self.variant, self.aspect, self.show_text = variant, aspect, show_text
        self.W, self.H = ASPECTS[aspect]
        self.dur = self.V["dur"]
        self.nframes = int(self.dur * FPS)
        # font scale: squarer frames get smaller type
        self.fs = min(1.0, (self.H / 1920) * 1.34)
        self._fc = {}
        self._vig = None
        base_w = 1350
        base_h = int(base_w * self.H / self.W)
        self.SRC = {k: self._prep(os.path.join(HERE, "img", v), base_w, base_h)
                    for k, v in {"jack": "04_jack.png", "dark": "02_hero_dark.png",
                                 "white": "01_hero_white.png",
                                 "person": "03_person.png"}.items()}
        self.GRAINS = [(np.random.randn(self.H, self.W, 1) * 3.1).astype(np.float32)
                       for _ in range(6)]

    # ------------------------------------------------------------ helpers
    def font(self, path, size):
        size = max(12, int(size * self.fs))
        k = (path, size)
        if k not in self._fc:
            self._fc[k] = ImageFont.truetype(path, size)
        return self._fc[k]

    def y(self, ref):
        """Map a 9:16-reference y (out of 1920) onto this aspect."""
        return self.H * (ref / 1920.0)

    @staticmethod
    def _prep(path, bw, bh):
        im = Image.open(path).convert("RGB")
        sw, sh = im.size
        tgt = bw / bh
        if sw / sh > tgt:
            nw = int(sh * tgt)
            im = im.crop(((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh))
        else:
            nh = int(sw / tgt)
            im = im.crop((0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh))
        return im.resize((bw, bh), Image.LANCZOS)

    def kenburns(self, key, p, z0, z1, c0=(0.5, 0.5), c1=(0.5, 0.5), extra=1.0):
        im = self.SRC[key]; BW, BH = im.size
        z = (z0 + (z1 - z0) * ease_in_out(p)) * extra
        cw, ch = BW / z, BH / z
        cx = (c0[0] + (c1[0] - c0[0]) * ease_in_out(p)) * BW
        cy = (c0[1] + (c1[1] - c0[1]) * ease_in_out(p)) * BH
        l = clamp(cx - cw / 2, 0, BW - cw); t = clamp(cy - ch / 2, 0, BH - ch)
        return im.crop((int(l), int(t), int(l + cw), int(t + ch))).resize(
            (self.W, self.H), Image.BILINEAR)

    def vignette(self):
        if self._vig is None:
            yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
            d = np.sqrt(((xx - self.W/2)/(self.W*0.72))**2
                        + ((yy - self.H/2)/(self.H*0.72))**2)
            self._vig = np.clip(1.0 - 0.55*np.clip(d-0.35, 0, None)**1.6,
                                0.35, 1.0)[..., None]
        return self._vig

    def scrim(self, img, top=None, bottom=None, color=(0, 0, 0)):
        a = np.asarray(img).astype(np.float32)
        if bottom:
            h0, s = bottom; h0 = self.y(h0)
            g = np.clip((np.arange(self.H) - (self.H-h0))/h0, 0, 1)[:, None, None]**1.4 * s
            a = a*(1-g) + np.array(color, np.float32)*g
        if top:
            h0, s = top; h0 = self.y(h0)
            g = np.clip((h0 - np.arange(self.H))/h0, 0, 1)[:, None, None]**1.4 * s
            a = a*(1-g) + np.array(color, np.float32)*g
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

    # ------------------------------------------------------------ text
    def track(self, d, xy, text, fnt, fill, tracking=0):
        widths = [d.textlength(c, font=fnt) for c in text]
        total = sum(widths) + tracking * max(0, len(text) - 1)
        x = xy[0] - total / 2
        for c, cw in zip(text, widths):
            d.text((x, xy[1]), c, font=fnt, fill=fill)
            x += cw + tracking
        return total

    def tw(self, d, text, fnt, tracking=0):
        return sum(d.textlength(c, font=fnt) for c in text) + tracking*max(0, len(text)-1)

    def fit(self, d, text, size, tracking=0, floor=26):
        max_w = self.W - 150
        s = size
        while s > floor and self.tw(d, text, self.font(FB, s), tracking) > max_w:
            s -= 2
        return self.font(FB, s)

    def soft(self, L, d, xy, text, fnt, color, tracking, alpha, sa=170, blur=10):
        sh = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        self.track(ImageDraw.Draw(sh), (xy[0], xy[1]+4), text, fnt,
                   (0, 0, 0, int(sa*alpha)), tracking)
        L.alpha_composite(sh.filter(ImageFilter.GaussianBlur(blur)))
        self.track(d, xy, text, fnt, (*color, int(255*alpha)), tracking)

    def block(self, L, d, lines, cy, size, color, tracking=6, alpha=1.0, dy=0.0,
              lh=1.14, accent_idx=None, shadow=True):
        fitted = [self.fit(d, ln, size, tracking) for ln in lines]
        fnt = min(fitted, key=lambda f: f.size)
        step = int(fnt.size * lh)
        y0 = cy - step * len(lines) / 2 + dy
        for i, ln in enumerate(lines):
            col = CYAN if accent_idx == i else color
            if shadow:
                sh = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
                self.track(ImageDraw.Draw(sh), (self.W//2, y0+i*step+5), ln, fnt,
                           (0, 0, 0, int(150*alpha)), tracking)
                L.alpha_composite(sh.filter(ImageFilter.GaussianBlur(9)))
            self.track(d, (self.W//2, y0+i*step), ln, fnt,
                       (*col, int(255*alpha)), tracking)

    def pill(self, d, text, cy, alpha, fg=CYAN, size=38):
        fnt = self.font(FB, size)
        padx, pady = int(34*self.fs), int(18*self.fs)
        tw = self.tw(d, text, fnt, 4) + padx*2
        th = fnt.size + pady*2
        x0, y0 = self.W//2 - tw//2, int(cy - th//2)
        d.rounded_rectangle([x0, y0, x0+tw, y0+th], radius=th//2,
                            fill=(0, 0, 0, int(150*alpha)),
                            outline=(*fg, int(200*alpha)), width=3)
        self.track(d, (self.W//2, y0+pady-3), text, fnt, (*fg, int(255*alpha)), 4)

    # ------------------------------------------------------------ layer
    def build_layer(self, t):
        V = self.V
        L = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        d = ImageDraw.Draw(L)

        if self.show_text:
            # hook
            t0, t1 = V["hook"]
            a, _ = cue(t, t0, t1, 0.18, 0.22)
            if a > 0:
                self.block(L, d, ["YOU'RE HEARING", "MUSIC WRONG."], self.y(1230),
                           108, WHITE, 4, a,
                           (1-ease_out(min(1, (t-t0)/0.35)))*34, accent_idx=1)

            # scene 2
            for txt, ct0, ct1, pill_txt, acc in V["s2"]:
                a, _ = cue(t, ct0, ct1)
                if a <= 0: continue
                lines = txt.split("|")
                self.block(L, d, lines, self.y(1180), 112 if len(lines) > 2 else 130,
                           WHITE, 4, a, (1-ease_out(min(1, (t-ct0)/0.3)))*30,
                           accent_idx=(len(lines)-1) if acc else None)
                self.pill(d, pill_txt, self.y(1520), a,
                          fg=CYAN if acc else (255, 90, 90))

            # scene 3 features
            nf = len(V["feats"])
            for i, (txt, sub, ct0, ct1) in enumerate(V["feats"]):
                a, _ = cue(t, ct0, ct1, 0.20, 0.16)
                if a <= 0: continue
                sl = (1-ease_out(min(1, (t-ct0)/0.32)))*40
                self.block(L, d, [txt], self.y(1305), 96, INK, 3, a, sl, shadow=False)
                self.track(d, (self.W//2, self.y(1382)+sl), sub, self.font(FB, 42),
                           (86, 94, 102, int(235*a)), 9)
                rw = int(300*self.fs*ease_out(min(1, (t-ct0)/0.5)))
                d.rectangle([self.W//2-rw//2, self.y(1215)+sl,
                             self.W//2+rw//2, self.y(1215)+sl+7], fill=(*CYAN, int(255*a)))
                for k in range(nf):
                    cxk = self.W//2 - (nf-1)*22 + k*44
                    d.ellipse([cxk-7, self.y(1470)-7, cxk+7, self.y(1470)+7],
                              fill=(*(CYAN if k == i else (200, 204, 208)), int(255*a)))

            # scene 4
            txt, ct0, ct1 = V["s4a"]
            a, _ = cue(t, ct0, ct1)
            if a > 0:
                self.block(L, d, txt.split("|"), self.y(1210), 104, WHITE, 4, a,
                           (1-ease_out(min(1, (t-ct0)/0.3)))*30)
            ct0, ct1 = V["s4b"]
            a, _ = cue(t, ct0, ct1)
            if a > 0:
                sc = 1 + 0.06*(1-ease_out(min(1, (t-ct0)/0.45)))
                self.block(L, d, ["THIS SOUNDS"], self.y(1150), int(96*sc), WHITE, 6, a)
                self.block(L, d, ["EXPENSIVE."], self.y(1290), int(150*sc), CYAN, 2, a)

            # scene 5 CTA
            ct0, ct1 = V["cta"]
            a, _ = cue(t, ct0, ct1, 0.28, 0.35)
            if a > 0:
                sl = (1-ease_out(min(1, (t-ct0)/0.4)))*46
                self.soft(L, d, (self.W//2, self.y(880)+sl), "WIRED. UNCOMPRESSED.",
                          self.font(FB, 42), (205, 213, 220), 11, a)
                self.block(L, d, ["LINK IN BIO"], self.y(1075)+sl, 132, WHITE, 3, a)
                pulse = 1 + 0.035*math.sin((t-ct0)*5.2)
                bw = int(min(self.W-120, 880*self.fs*pulse)); bh = int(132*self.fs)
                x0, y0 = self.W//2-bw//2, int(self.y(1215)+sl)
                d.rounded_rectangle([x0, y0, x0+bw, y0+bh], radius=int(22*self.fs),
                                    fill=(*CYAN, int(255*a)))
                offer = "FIRST 100 ORDERS · 20% OFF"
                s = 62
                while s > 24 and self.tw(d, offer, self.font(FB, s), 3) > bw-60:
                    s -= 2
                fo = self.font(FB, s)
                self.track(d, (self.W//2, y0+(bh-fo.size)//2-6), offer, fo,
                           (6, 14, 18, int(255*a)), 3)
                self.soft(L, d, (self.W//2, self.y(1400)+sl), "while stock lasts",
                          self.font(FR, 38), (188, 196, 204), 4, a, 150, 8)

            # progress bar
            pw = int(self.W * (t/self.dur))
            d.rectangle([0, self.H-8, self.W, self.H], fill=(255, 255, 255, 42))
            d.rectangle([0, self.H-8, pw, self.H], fill=(*CYAN, 220))

        # impact flash (kept in clean plates — it's sound-design sync, not text)
        if 0.34 <= t < 0.52:
            f = 1 - (t-0.34)/0.18
            d.rectangle([0, 0, self.W, self.H], fill=(255, 255, 255, int(150*f*f)))
        return L

    # ------------------------------------------------------------ frame
    def render_frame(self, i):
        t = i / FPS
        S1, S2, S3, S4, S5 = self.V["scenes"]
        DROP, DUR = self.V["drop"], self.dur

        if t < S2:
            p = (t-S1)/(S2-S1)
            bg = self.kenburns("jack", p, 1.02, 1.22, (0.52, 0.48), (0.46, 0.52))
            bg = self.scrim(bg, bottom=(1100, 0.68), top=(300, 0.35))
        elif t < S3:
            p = (t-S2)/(S3-S2)
            bg = self.kenburns("dark", p, 1.20, 1.02, (0.5, 0.42), (0.5, 0.52))
            bg = self.scrim(bg, bottom=(1150, 0.72), top=(260, 0.30))
        elif t < S4:
            p = (t-S3)/(S4-S3)
            bg = self.kenburns("white", p, 1.04, 1.20, (0.5, 0.44), (0.54, 0.52))
            bg = self.scrim(bg, bottom=(1080, 0.92 if self.show_text else 0.40),
                            color=(255, 255, 255))
        elif t < S5:
            p = (t-S4)/(S5-S4)
            punch = 1 + 0.085*(1-ease_out((t-DROP)/0.45)) if t < DROP+0.45 else 1.0
            bg = self.kenburns("person", p, 1.06, 1.24, (0.5, 0.44), (0.46, 0.5), punch)
            bg = self.scrim(bg, bottom=(1150, 0.74), top=(240, 0.28))
        else:
            p = (t-S5)/(DUR-S5)
            bg = self.kenburns("dark", p, 1.30, 1.06, (0.5, 0.5), (0.5, 0.46))
            bg = self.scrim(bg, bottom=(1520, 0.74 if self.show_text else 0.35),
                            top=(760, 0.50 if self.show_text else 0.28))

        arr = np.asarray(bg).astype(np.float32)
        if S3 <= t < S4:
            arr = np.clip((arr-128)*1.04+132, 0, 255)
        else:
            arr[..., 2] *= 1.03; arr[..., 0] *= 0.985
        arr *= self.vignette()
        arr += self.GRAINS[i % len(self.GRAINS)]
        if DROP <= t < DROP+0.16:
            arr += 90*(1-(t-DROP)/0.16)**2
        if t < 0.35: arr *= (t/0.35)**0.8
        if t > DUR-0.45: arr *= max(0.0, (DUR-t)/0.45)

        f = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
        f.alpha_composite(self.build_layer(t))
        return f.convert("RGB")

    def run(self, out_path):
        audio = os.path.join(HERE, f"master_audio_{self.variant}.wav")
        cmd = [FF, "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{self.W}x{self.H}", "-r", str(FPS), "-i", "pipe:0",
               "-i", audio,
               "-c:v", "libx264", "-preset", "medium", "-crf", "21",
               "-maxrate", "9M", "-bufsize", "16M",
               "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
               "-movflags", "+faststart", "-r", str(FPS),
               "-c:a", "aac", "-b:a", "160k", "-ar", "44100",
               "-shortest", out_path]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(self.nframes):
            proc.stdin.write(self.render_frame(i).tobytes())
            if i % 90 == 0:
                print(f"    {os.path.basename(out_path)} {i}/{self.nframes}", flush=True)
        proc.stdin.close(); proc.wait()
        return proc.returncode


def clamp(x, a=0.0, b=1.0): return max(a, min(b, x))
def ease_out(x): return 1 - (1-clamp(x))**3
def ease_in_out(x): x = clamp(x); return 3*x*x - 2*x*x*x

def cue(t, t0, t1, fin=0.22, fout=0.20):
    if t < t0 or t > t1: return 0.0, 0.0
    a = 1.0
    if t < t0+fin:  a = ease_out((t-t0)/fin)
    if t > t1-fout: a = min(a, ease_out((t1-t)/fout))
    return clamp(a), clamp((t-t0)/max(1e-6, t1-t0))


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 else "full"
    aspect  = sys.argv[2] if len(sys.argv) > 2 else "9x16"
    mode    = sys.argv[3] if len(sys.argv) > 3 else "text"
    show    = mode != "clean"
    tag = f"{variant}_{aspect}" + ("" if show else "_clean")
    out = os.path.join(HERE, "out", f"earbuds_{tag}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = Renderer(variant, aspect, show)
    print(f"[{tag}] {r.W}x{r.H}  {r.nframes} frames  {r.dur}s")
    rc = r.run(out)
    print(f"[{tag}] done rc={rc} -> {out}")

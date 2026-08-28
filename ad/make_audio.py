"""Sound design + VO mix. Builds both the full (27.8s) and short (~18.7s) cuts."""
import numpy as np, subprocess, os, sys, wave, imageio_ffmpeg

SR = 44100
FF = imageio_ffmpeg.get_ffmpeg_exe()
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- variants
VARIANTS = {
    "full": dict(
        total=27.80, drop=16.88, body_start=3.55, body_end=16.60,
        groove_end=22.50, cta_start=22.50, cta_end=26.90, swell=3.05,
        riser_at=15.72,
        vo=[("vo/01_hook.mp3", 0.62), ("vo/02_body1.mp3", 3.78),
            ("vo/03_body2.mp3", 8.28), ("vo/04_body3.mp3", 17.12),
            ("vo/05_cta.mp3", 22.86)],
    ),
    "short": dict(
        total=17.90, drop=10.16, body_start=2.90, body_end=10.05,
        groove_end=14.45, cta_start=14.45, cta_end=17.35, swell=2.52,
        riser_at=9.05, trim=True,
        vo=[("vo/01_hook.mp3", 0.38), ("vo/09_body1_tight.mp3", 2.88),
            ("vo/10_body2_tight.mp3", 6.23), ("vo/07_body3_short.mp3", 10.30),
            ("vo/08_cta_short.mp3", 14.55)],
    ),
}


def build(name):
    V = VARIANTS[name]
    TOTAL = V["total"]

    def n(t): return int(t * SR)
    buf = np.zeros((n(TOTAL) + SR, 2), dtype=np.float64)

    def add(sig, t, gain=1.0, pan=0.0):
        s = n(t)
        if s >= len(buf): return
        if sig.ndim == 1:
            sig = np.stack([sig * min(1.0, 1.0 - pan), sig * min(1.0, 1.0 + pan)], axis=1)
        sig = sig * gain
        e = min(s + len(sig), len(buf))
        buf[s:e] += sig[: e - s]

    def env(len_s, a=0.002, curve=3.0):
        L = n(len_s); t = np.linspace(0, 1, L)
        at = max(1, n(a)); e = np.ones(L)
        e[:at] = np.linspace(0, 1, at); e[at:] = (1 - t[at:]) ** curve
        return e

    def sine(f, len_s):
        t = np.arange(n(len_s)) / SR
        return np.sin(2 * np.pi * f * t)

    def noise(len_s): return np.random.uniform(-1, 1, n(len_s))

    def msum(*sigs):
        L = max(len(s) for s in sigs); out = np.zeros(L)
        for s in sigs: out[: len(s)] += s
        return out

    def lowpass(x, cutoff):
        a = np.exp(-2 * np.pi * cutoff / SR)
        y = np.empty_like(x); prev = 0.0
        for i in range(len(x)):
            prev = (1 - a) * x[i] + a * prev; y[i] = prev
        return y

    def highpass(x, cutoff): return x - lowpass(x, cutoff)

    # ------------------------------------------------------------ elements
    def kick(dur=0.42, f0=125, f1=42):
        t = np.arange(n(dur)) / SR
        fs = f1 + (f0 - f1) * np.exp(-t * 26)
        body = np.sin(2 * np.pi * np.cumsum(fs) / SR) * np.exp(-t * 7.5)
        click = noise(0.006) * np.exp(-np.linspace(0, 1, n(0.006)) * 9) * 0.35
        out = body.copy(); out[: len(click)] += click
        return np.tanh(out * 1.7) * 0.9

    def sub808(dur=1.5, f0=95, f1=36):
        t = np.arange(n(dur)) / SR
        fs = f1 + (f0 - f1) * np.exp(-t * 11)
        return np.tanh(np.sin(2 * np.pi * np.cumsum(fs) / SR) * 1.5) * np.exp(-t * 1.9)

    def hat(dur=0.045):
        return highpass(noise(dur), 6500) * np.exp(-np.linspace(0, 1, n(dur)) * 38) * 0.5

    def pluck(freq, dur=0.55):
        t = np.arange(n(dur)) / SR
        x = (np.sin(2*np.pi*freq*t) * 0.6 + np.sin(2*np.pi*freq*2*t) * 0.22
             + np.sin(2*np.pi*freq*3*t) * 0.10)
        return x * np.exp(-t * 6.5)

    def jack_click():
        c1 = highpass(noise(0.010), 2200) * np.exp(-np.linspace(0,1,n(0.010))*14)
        c2 = highpass(noise(0.022), 1400) * np.exp(-np.linspace(0,1,n(0.022))*11)
        ring = msum(sine(3100, 0.10) * env(0.10, curve=5) * 0.10,
                    sine(4700, 0.07) * env(0.07, curve=5) * 0.05)
        out = np.zeros(n(0.16)); out[: len(c1)] += c1 * 0.85
        out[n(0.030):n(0.030)+len(c2)] += c2 * 0.7
        out[n(0.030):n(0.030)+len(ring)] += ring
        return out

    def impact_pop():
        t = np.arange(n(1.5)) / SR
        fs = 38 + 90 * np.exp(-t * 15)
        boom = np.sin(2 * np.pi * np.cumsum(fs) / SR) * np.exp(-t * 2.6)
        crack = highpass(noise(0.09), 1800) * np.exp(-np.linspace(0,1,n(0.09))*22) * 0.5
        out = boom * 0.95; out[: len(crack)] += crack
        return np.tanh(out * 1.3)

    def riser(dur=1.1):
        t = np.arange(n(dur)) / SR; x = t / dur
        nz = highpass(noise(dur), 900) * (x ** 2.2) * 0.45
        fs = 200 + 1500 * (x ** 2.6)
        tone = np.sin(2 * np.pi * np.cumsum(fs) / SR) * (x ** 3) * 0.22
        return (nz + tone) * 0.9

    def reverse_swell(dur=0.7):
        return highpass(noise(dur), 700) * (np.linspace(0, 1, n(dur)) ** 2.5) * 0.3

    # ------------------------------------------------------------ arrangement
    BEAT = 60.0 / 90
    A = [110.00, 130.81, 164.81, 196.00]

    t = np.arange(n(TOTAL)) / SR
    lfo = 1 + 0.14 * np.sin(2 * np.pi * 0.07 * t)
    drone = (np.sin(2*np.pi*55*t) * 0.5 + np.sin(2*np.pi*82.4*t) * 0.16) * lfo
    drone *= np.clip(t / 1.2, 0, 1) * np.clip((TOTAL - t) / 1.5, 0, 1)
    add(drone, 0.0, gain=0.055)

    add(jack_click(), 0.16, gain=0.85)
    add(impact_pop(), 0.34, gain=0.72)
    add(reverse_swell(0.6), V["swell"], gain=0.5)

    step, tt = 0, V["body_start"]
    while tt < V["body_end"]:
        b = step % 8
        if b in (0, 4): add(kick(), tt, gain=0.30 if tt < V["body_start"] + 4.5 else 0.38)
        if b in (2, 6): add(hat(), tt, gain=0.16)
        if b % 2 == 1:  add(hat(0.03), tt, gain=0.07)
        if b in (0, 3, 6):
            add(pluck(A[(step // 2) % 4] * 2, 0.5), tt, gain=0.075,
                pan=0.25 if b == 3 else -0.2)
        tt += BEAT / 2; step += 1

    add(riser(1.15), V["riser_at"], gain=0.34)

    D = V["drop"]
    add(sub808(1.8, 100, 35), D, gain=0.95)
    add(kick(0.5), D, gain=0.95)
    add(impact_pop() * 0.5, D, gain=0.45)

    step, tt = 0, D
    while tt < V["groove_end"]:
        b = step % 8
        if b in (0, 3, 4, 6): add(kick(), tt, gain=0.50)
        if b in (2, 6): add(hat(0.05), tt, gain=0.26)
        if b % 2 == 1:  add(hat(0.028), tt, gain=0.12)
        if b in (0, 4):  add(sub808(0.8, 80, 40), tt, gain=0.34)
        if b in (1, 5, 7):
            add(pluck(A[(step // 2) % 4] * 2, 0.45), tt, gain=0.10,
                pan=0.3 if b == 5 else -0.25)
        tt += BEAT / 2; step += 1

    step, tt = 0, V["cta_start"]
    while tt < V["cta_end"]:
        b = step % 8
        if b in (0, 4): add(kick(), tt, gain=0.42)
        if b in (2, 6): add(hat(0.05), tt, gain=0.20)
        if b in (0, 3, 6): add(pluck(A[(step // 2) % 4] * 2, 0.5), tt, gain=0.085)
        tt += BEAT / 2; step += 1
    add(sub808(1.6, 70, 41), V["cta_end"] - 0.3, gain=0.42)

    MUSIC = buf.copy()

    # ------------------------------------------------------------ VO
    VO = np.zeros_like(buf); spans = []
    for path, t0 in V["vo"]:
        cmd = [FF, "-v", "error", "-i", os.path.join(HERE, path),
               "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        a = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)
        if V.get("trim"):
            m = np.abs(a).max(1); thr = m.max() * 0.012
            idx = np.where(m > thr)[0]
            if len(idx):
                s0 = max(0, idx[0] - n(0.05)); e0 = min(len(a), idx[-1] + n(0.08))
                a = a[s0:e0]
        a = a / (np.max(np.abs(a)) or 1.0) * 0.92
        s = n(t0); e = min(s + len(a), len(VO))
        VO[s:e] += a[: e - s]
        spans.append((t0, t0 + len(a) / SR))
        print(f"  {path:26s} {t0:6.2f} -> {t0 + len(a)/SR:6.2f}")

    duck = np.ones(len(buf))
    for s_t, e_t in spans:
        s, e = n(max(0, s_t - 0.22)), n(min(TOTAL, e_t + 0.30))
        ramp = n(0.20); seg = np.full(max(0, e - s), 0.34)
        if len(seg) > 2 * ramp:
            seg[:ramp] = np.linspace(1.0, 0.34, ramp)
            seg[-ramp:] = np.linspace(0.34, 1.0, ramp)
        duck[s:e] = np.minimum(duck[s:e], seg)
    MUSIC *= lowpass(duck, 30)[:, None]

    mix = np.tanh((MUSIC + VO) * 1.12) * 0.94
    fo = n(0.5); mix[-fo:] *= np.linspace(1, 0, fo)[:, None]
    mix = mix[: n(TOTAL)]
    mix /= max(1.0, np.max(np.abs(mix)) / 0.97)

    out = os.path.join(HERE, f"master_audio_{name}.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    print(f"wrote {out}  {len(mix)/SR:.2f}s  peak={np.max(np.abs(mix)):.3f}\n")
    return spans


if __name__ == "__main__":
    for v in (sys.argv[1:] or ["full", "short"]):
        print(f"=== {v} ===")
        build(v)

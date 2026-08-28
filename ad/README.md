# Wired Earbuds — Ad Creative

Scenario 3: sound-quality / budget audiophile. Vertical-first social ad with
synthesized VO, music and sound design. Built with Pillow + numpy + ffmpeg
(**not** the VideoCrafter model in this repo — that only makes 1.6s silent clips).

## Deliverables — `out/`

| File | Format | Length | Use |
|---|---|---|---|
| `earbuds_short_9x16.mp4` | 1080×1920 | **17.9s** | **TikTok / Reels / Shorts — lead cut** |
| `earbuds_full_9x16.mp4` | 1080×1920 | 27.8s | Full script, vertical |
| `earbuds_short_9x16_clean.mp4` | 1080×1920 | 17.9s | **No text** — add your own captions |
| `earbuds_full_9x16_clean.mp4` | 1080×1920 | 27.8s | No text, full length |
| `earbuds_short_4x5.mp4` | 1080×1350 | 17.9s | IG/FB feed (4:5 = max feed real estate) |
| `earbuds_full_4x5.mp4` | 1080×1350 | 27.8s | Feed, full length |
| `earbuds_short_1x1.mp4` | 1080×1080 | 17.9s | Square feed / carousels |
| `earbuds_full_1x1.mp4` | 1080×1080 | 27.8s | Square, full length |

`thumbnail.jpg` — poster frame ("THIS SOUNDS EXPENSIVE").

All: H.264 high profile, yuv420p, 30fps, AAC 160k stereo, `+faststart`.
Mix averages ≈ −14 dBFS, peaks −10.5 on the drop, no clipping.

## Structure

**Full cut (27.8s)** — jack click + boom hook → Bluetooth vs wired → 4 feature
cards on white → bass drop + listener → CTA.

**Short cut (17.9s)** — same arc, tighter VO lines, 3 feature cards, drop at 10.16s.
Retention on short-form falls off hard past ~20s, so this is the one to run first.

## Rebuilding

```bash
python3 make_audio.py                      # both master_audio_*.wav
python3 render.py short 9x16 text          # variant, aspect, text|clean
python3 render.py full  4x5  clean
```

- `make_audio.py` — all SFX synthesized from scratch (jack click = two noise
  ticks + metallic ring; drop = pitch-swept 808 + 1.1s riser). 90 BPM bed in
  A minor, sidechain-ducked ~10 dB under every VO line.
- `render.py` — `Renderer(variant, aspect, show_text)`. Layout is expressed in
  9:16 reference pixels and mapped per aspect; type scales with frame height.
- `img/` — product/lifestyle stills. `vo/` — voiceover clips.

## Notes / caveats

- **The product imagery is AI-generated**, matched to the reference screenshot
  (chrome EarPods-style buds, gray cable, white inline +/− remote). Swap real
  photography into `img/` and re-render before running paid media.
- The model in `img/03_person.png` is AI-generated — no release needed, but
  also not a real endorsement.
- **Claims:** "uncompressed" and "no codec latency" are defensible for analog
  wired output. "Zero lag" as an absolute can get flagged by ad review —
  consider "no Bluetooth lag". "First 100 orders / 20% off" must be honoured as
  stated.

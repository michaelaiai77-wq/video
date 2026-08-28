# VideoCrafter — How This Repo Works

A walkthrough of the codebase: what each piece does, how a video actually gets
generated, and where to look when you want to change something.

---

## 1. What this project is

VideoCrafter (1 & 2, from Tencent AI Lab / AILab-CVC) is a **latent video
diffusion model** (the code calls it LVDM). It does two things:

| Mode | Input | Output |
|------|-------|--------|
| **T2V** (`--mode base`) | a text prompt | a 16-frame video (320×512, or 576×1024 with the v1 model) |
| **I2V** (`--mode i2v`) | a text prompt **+** a reference image | a 16-frame video that animates that image |

The core idea is the same as Stable Diffusion, with a time axis bolted on:
instead of denoising a `4×64×64` image latent, it denoises a
`4×16×40×64` **video latent** (channels × frames × height × width), then decodes
each frame back to pixels with an SD-style VAE.

Everything is inference-only in this repo — there is no training loop, no
dataloader, no optimizer config. The `pytorch_lightning` inheritance is
vestigial scaffolding from the training codebase.

---

## 2. Directory map

```
video/
├── configs/                     # YAML model definitions (one per checkpoint)
│   ├── inference_t2v_512_v2.0.yaml    ← VideoCrafter2, the good one
│   ├── inference_t2v_512_v1.0.yaml
│   ├── inference_t2v_1024_v1.0.yaml   ← 576×1024 T2V
│   └── inference_i2v_512_v1.0.yaml    ← image-to-video
│
├── lvdm/                        # THE MODEL — everything of substance lives here
│   ├── models/
│   │   ├── ddpm3d.py            # DDPM / LatentDiffusion / LatentVisualDiffusion
│   │   ├── autoencoder.py       # AutoencoderKL (the VAE)
│   │   ├── samplers/ddim.py     # DDIM sampler + classifier-free guidance
│   │   └── utils_diffusion.py   # beta schedules, timestep embeddings
│   ├── modules/
│   │   ├── networks/
│   │   │   ├── openaimodel3d.py # the 3D U-Net (the thing being denoised by)
│   │   │   └── ae_modules.py    # VAE encoder/decoder blocks
│   │   ├── attention.py         # SpatialTransformer + TemporalTransformer
│   │   ├── encoders/
│   │   │   ├── condition.py     # frozen CLIP text/image encoders
│   │   │   └── ip_resampler.py  # IP-Adapter–style image token projector
│   │   └── x_transformer.py     # mostly unused legacy
│   ├── basics.py, common.py, distributions.py, ema.py
│
├── scripts/
│   ├── evaluation/
│   │   ├── inference.py         # ← main CLI entry point
│   │   ├── funcs.py             # sampling wrapper, ckpt loading, video saving
│   │   └── ddp_wrapper.py       # multi-GPU launcher
│   ├── gradio/{t2v_test,i2v_test}.py   # thin wrappers used by the web UI
│   ├── run_text2video.sh        # ← copy-pasteable T2V invocation
│   └── run_image2video.sh       # ← copy-pasteable I2V invocation
│
├── gradio_app.py                # local web demo
├── predict.py                   # Cog / Replicate entry point
├── cog.yaml                     # Cog container spec
├── utils/utils.py               # instantiate_from_config (the config → object glue)
├── prompts/                     # sample prompts + sample conditioning images
└── assets/                      # demo GIFs shown in the README
```

**Rule of thumb:** the YAML in `configs/` is a serialized object graph. Every
`target:` is a Python import path and every `params:` block is its `__init__`
kwargs, resolved by `utils.utils.instantiate_from_config`. So reading a config
top-to-bottom tells you exactly which classes get built.

---

## 3. The four models that make up the system

A single checkpoint (`model.ckpt`, ~10 GB) contains all of these:

### a) VAE — `lvdm/models/autoencoder.py::AutoencoderKL`
Standard Stable-Diffusion VAE, 4 latent channels, **8× spatial downsampling**.
It is 2D only — it has no idea time exists. Video frames are folded into the
batch dimension (`encode_first_stage_2DAE` / `decode_first_stage_2DAE` in
`ddpm3d.py`) and encoded/decoded one at a time. This is why 320×512 pixels
becomes a 40×64 latent, matching `image_size: [40, 64]` in the configs.

`scale_factor: 0.18215` is the usual SD latent normalization constant.

### b) Text encoder — `condition.py::FrozenOpenCLIPEmbedder`
OpenCLIP ViT-H/14, `layer: penultimate`. Produces a `[B, 77, 1024]` sequence of
text tokens → this is the cross-attention `context`. Frozen; `context_dim: 1024`
in the U-Net config has to match it.

### c) Image encoder (I2V only) — `condition.py::FrozenOpenCLIPImageEmbedderV2`
Encodes the conditioning image to CLIP visual tokens, which are then projected
by a **Resampler** (`ip_resampler.py`, `finegrained: true` → 16 query tokens,
4 layers, 12 heads) into the same 1024-d space as the text.
See `LatentVisualDiffusion.get_image_embeds` (`ddpm3d.py:689`).

The image tokens are **concatenated onto the text tokens**:
```python
imtext_cond = torch.cat([text_emb, img_emb], dim=1)   # [B, 77+16, 1024]
```
That's it — the whole I2V mechanism is "extra tokens in the cross-attention
context." No latent concatenation, no inpainting mask. (This is why the README
recommends DynamiCrafter for serious I2V work; conditioning is fairly weak.)

### d) 3D U-Net — `openaimodel3d.py::UNetModel`
The denoiser, and the only part actually trained for video. ~1.4B params.
`model_channels: 320`, `channel_mult: [1,2,4,4]`, `num_res_blocks: 2`,
`num_head_channels: 64` — i.e. the SD 2.1 U-Net skeleton, plus temporal layers.

---

## 4. Inside the U-Net: how it handles time

`UNetModel.forward` (`openaimodel3d.py:534`) is the clearest window into the
design. Read it in five beats:

**1. Timestep + FPS embedding**
```python
emb = self.time_embed(timestep_embedding(timesteps, ...))
if self.fps_cond:
    emb += self.fps_embedding(timestep_embedding(fps, ...))
```
`fps_cond: true` means **frame rate is a conditioning signal**, embedded exactly
like the diffusion timestep and added to it. That's why `inference.py` passes
`--fps` into the model. Higher fps at sample time ≈ requesting faster/denser
motion. (`--savefps` is unrelated: it's just the playback rate of the written
file.)

**2. Flatten time into batch**
```python
context = context.repeat_interleave(repeats=t, dim=0)
emb     = emb.repeat_interleave(repeats=t, dim=0)
x = rearrange(x, 'b c t h w -> (b t) c h w')
```
For all spatial work, 16 frames are just 16 more images in the batch. Every 2D
convolution and every spatial attention is literally the pretrained image model.

**3. Spatial blocks** — `attention.py::SpatialTransformer`, unchanged from SD:
self-attention over `h×w`, then cross-attention into the CLIP context.

**4. Temporal blocks** — this is the actual video contribution. Two kinds:
- `TemporalConvBlock` (`openaimodel3d.py:237`) — 1D convs along `t`, inserted
  after each ResBlock (`temporal_conv: true`).
- `TemporalTransformer` (`attention.py:281`) — reshapes to
  `'b c t h w -> (b h w) c t'` so each **spatial pixel becomes a sequence of 16
  timesteps** and attends across them. `temporal_selfatt_only: true` means these
  do self-attention only (no text cross-attention).
  `use_causal_attention: false` → every frame sees every other frame.
  `use_relative_position: false` → v2 dropped relative position bias.

  Both temporal modules end in `zero_module(...)` output projections, so at init
  they're identity — the standard trick for grafting new layers onto a
  pretrained image model without destroying it.

- `addition_attention: true` adds one extra temporal attention (`init_attn`)
  right after the very first input block.

**5. Unflatten** back to `b c t h w`.

**The one-sentence summary of the architecture:** it's SD 2.1's U-Net with
zero-initialized temporal conv + temporal self-attention interleaved after every
spatial block, plus an FPS embedding added to the timestep embedding.

---

## 5. Diffusion / sampling

### The wrapper chain
```
DDPM (ddpm3d.py:38)
 └── LatentDiffusion (ddpm3d.py:327)          ← T2V
      └── LatentVisualDiffusion (ddpm3d.py:660) ← I2V, adds embedder + projector
```
`DiffusionWrapper` (`ddpm3d.py:696`) routes conditioning by
`conditioning_key: crossattn` → `diffusion_model(x, t, context=cc)`.

Noise schedule: scaled-linear, `linear_start=0.00085 → linear_end=0.012`,
1000 steps, `eps` parameterization. Same as SD.

### The "use_scale" trick (VideoCrafter-specific)
`use_scale: true`, `scale_b: 0.7` (`ddpm3d.py:362-376`). It builds a `scale_arr`
that ramps from 1.0 down to 0.7 over the first ~half of the schedule, and
modifies the forward process:
```python
x_t = sqrt(ᾱ_t) * scale_arr[t] * x_0 + sqrt(1-ᾱ_t) * ε
```
i.e. the signal is progressively *attenuated* on top of the normal noising. The
DDIM sampler mirrors it (`ddim.py:281-285`, dividing by `scale_t` and
re-multiplying by `scale_t_prev`). This shifts the effective SNR schedule and is
a big part of why VideoCrafter2 looks cleaner than v1. If you swap in a
different sampler, **this is the detail that will silently break your outputs.**

### The sampling loop
`funcs.py::batch_ddim_sampling` is the single function that does inference:
1. Build the unconditional embedding. `uncond_type: empty_seq` → run the text
   encoder on `""`. For I2V it *also* embeds a zero image and concatenates, so
   the conditional and unconditional contexts have matching token counts.
2. `DDIMSampler.sample(...)` → `ddim_sampling` → `p_sample_ddim` per step.
   Classifier-free guidance happens in `p_sample_ddim`: two U-Net passes (cond
   and uncond), combined as `e_uncond + scale * (e_cond - e_uncond)`.
   The shell scripts use `--unconditional_guidance_scale 12.0`, which is high —
   video diffusion needs it.
3. `decode_first_stage_2DAE` → pixels.
4. `save_videos` writes MP4s with `torchvision.io.write_video`.

Note `ddim_eta 1.0` in both shell scripts (fully stochastic DDIM), and
`x_T = None` so the initial noise comes from the global seed set by
`seed_everything(args.seed)`.

There's also a `conditional_guidance_scale_temporal` hook plumbed through for
"temporal CFG" — unused by the default scripts.

---

## 6. End-to-end trace of one generation

Running `sh scripts/run_text2video.sh`:

```
run_text2video.sh
  └─ scripts/evaluation/inference.py
      1. OmegaConf.load("configs/inference_t2v_512_v2.0.yaml")
      2. instantiate_from_config → builds LatentDiffusion
                                    (VAE + OpenCLIP + 3D U-Net)
      3. model.cuda(); load_model_checkpoint(model, "checkpoints/base_512_v2/model.ckpt")
      4. load_prompts("prompts/test_prompts.txt")   # one prompt per line
      5. noise_shape = [1, 4, 16, 40, 64]           # 320//8=40, 512//8=64
         fps = tensor([28])
      6. text_emb = model.get_learned_conditioning(prompts)   # [1,77,1024]
         cond = {"c_crossattn": [text_emb], "fps": fps}
      7. batch_ddim_sampling(...)  → 50 DDIM steps × 2 U-Net passes (CFG)
      8. decode_first_stage_2DAE   → [1,3,16,320,512] in [-1,1]
      9. save_videos → results/base_512_v2/0001.mp4
```

I2V is identical except step 6 also runs `load_image_batch` →
`model.get_image_embeds` → concat.

---

## 7. Key knobs, and what they actually do

| Flag | Effect |
|------|--------|
| `--unconditional_guidance_scale` | CFG strength. 12.0 default. Lower → softer/more diverse, higher → oversaturated. |
| `--ddim_steps` | Denoising steps. 50 is the sweet spot; 25 is usable and 2× faster. |
| `--ddim_eta` | 1.0 = stochastic, 0.0 = deterministic DDIM. |
| `--fps` | **Model conditioning**, not output framerate. Affects motion amount. |
| `--savefps` | Playback fps of the written MP4. Purely cosmetic. |
| `--frames` | Frame count. Defaults to `model.temporal_length` (16). Going higher works but degrades — temporal layers were trained at 16. |
| `--height/--width` | Must be multiples of 16. Off-distribution sizes look bad. |
| `--n_samples` | Variants per prompt (re-runs the sampler). |
| `--bs` | Prompts per batch. VRAM-bound. |
| `--seed` | Global; `x_T` is drawn from it. |

Checkpoint ↔ config ↔ resolution must all agree, or `load_state_dict(strict=True)`
in `funcs.py::load_model_checkpoint` will throw.

---

## 8. Entry points

- **CLI**: `sh scripts/run_text2video.sh` / `sh scripts/run_image2video.sh`
  (expects `checkpoints/base_512_v2/model.ckpt` etc. — download from HuggingFace).
- **Multi-GPU**: `scripts/evaluation/ddp_wrapper.py` shards the prompt list by
  rank (see the `indices` computation in `run_inference`).
- **Web UI**: `python gradio_app.py` → wraps `scripts/gradio/{t2v_test,i2v_test}.py`.
- **Container**: `cog predict` via `predict.py` + `cog.yaml`.

---

## 9. Gotchas worth knowing before you touch anything

1. **`inference.py` does `from funcs import ...`, not `from scripts.evaluation.funcs import ...`.**
   It only works because `funcs.py` does `sys.path.insert(1, ...)` and the script
   is launched such that its own directory is on the path. Moving files breaks it.
2. **CUDA is hard-coded**: `model.cuda(gpu_no)` with no device flag. Running on
   CPU or MPS requires editing `inference.py`, and `xformers` in
   `requirements.txt` is CUDA-only.
3. **`load_prompts` has a bug** (`funcs.py`): `f.close()` is inside the `for`
   loop. It happens to work on CPython, but it's wrong.
4. **Pinned old deps**: `torch==2.0.0`, `transformers==4.25.1`,
   `pytorch_lightning==1.8.3`, `numpy==1.24.2`, `einops==0.3.0`. Newer PyTorch
   also flipped `torch.load` to `weights_only=True` by default, which will break
   `load_model_checkpoint` on a pickled Lightning checkpoint.
5. **Checkpoint loading is `strict=True`** with a bare `try/except` that swallows
   the real error and retries — a genuine mismatch surfaces as a confusing
   second exception.
6. **`use_checkpoint: true`** = gradient checkpointing, on by default. It saves
   VRAM but costs speed, and is pointless under `torch.no_grad()` at inference.
7. **VRAM**: ~11–13 GB for 320×512, considerably more for 576×1024.

---

## 10. Where to make common changes

| I want to… | Go to |
|---|---|
| Run on CPU/MPS, or add a `--device` flag | `scripts/evaluation/inference.py:49` |
| Add a new sampler (DPM-Solver, Euler) | `lvdm/models/samplers/` — **must** replicate the `use_scale` logic |
| Change how CFG is computed | `lvdm/models/samplers/ddim.py::p_sample_ddim` |
| Accept prompts from stdin / an API | `scripts/evaluation/inference.py::run_inference` |
| Change output format (GIF, PNG frames) | `scripts/evaluation/funcs.py::save_videos` |
| Strengthen image conditioning | `lvdm/models/ddpm3d.py::LatentVisualDiffusion` + `ip_resampler.py` |
| Swap the text encoder | `configs/*.yaml` → `cond_stage_config` (must output 1024-d) |
| Add ControlNet/T2I-Adapter | `features_adapter` hook already exists in `UNetModel.forward` |

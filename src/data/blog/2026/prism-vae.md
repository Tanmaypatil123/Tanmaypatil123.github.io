---
title: "4K Images on a Small GPU, Without the Color Shift"
author: Tanmay
pubDatetime: 2026-12-28T20:30:00Z
slug: prism-vae
featured: false
draft: false
tags:
  - diffusion
  - vae
  - ideogram
  - inference
  - comfyui
description: "Decoding large images in tiles changes their colors. Running the same VAE in strips fixes it, uses 4x less GPU memory at 2048 px, and is faster than a normal decode."
canonicalURL: "https://tanmaypatil123.github.io/posts/2026/prism-vae"
---

> **TL;DR.** To save memory, large images are often decoded in blended tiles. For the VAE in Ideogram 4.6 and FLUX.2, that changes the colors: by **8 levels out of 255** on average in the 4096 × 4096 picture below. **PrismVAE** runs the same VAE, with the same weights, in strips that share the statistics of the whole picture. The error drops to **0.1 levels**, which is rounding. At 2048 × 2048 it takes **2.2 GB instead of 9.5 GB** and is **1.7× faster**. A 4096 × 4096 decode can run in **2.0 GB**. It works with [looped-diffusion](https://github.com/Tanmaypatil123/looped-diffusion), diffusers and ComfyUI.

<style>
.ev-fig{margin:1.6rem 0;border:1px solid var(--border);border-radius:14px;padding:1rem;background:color-mix(in srgb,var(--foreground) 3%,transparent)}
.ev-fig figcaption{font-size:.82rem;color:var(--foreground)!important;opacity:.8;margin-top:.6rem;line-height:1.45}
.ev-cmp{position:relative;aspect-ratio:1;overflow:hidden;border-radius:10px;background:#111}
.ev-cmp img{position:absolute;inset:0;width:100%;height:100%;margin:0!important;border-radius:0!important}
.ev-cmp .ev-top{clip-path:inset(0 0 0 var(--x,50%))}
.ev-cmp::after{content:"";position:absolute;top:0;bottom:0;left:var(--x,50%);width:2px;margin-left:-1px;background:#fff;pointer-events:none}
.ev-cmp span{position:absolute;top:.5rem;padding:.15rem .5rem;border-radius:6px;background:rgba(0,0,0,.65);color:#fff;font-size:.72rem;font-weight:600;pointer-events:none}
.ev-fig input{width:100%;margin:.7rem 0 0;accent-color:var(--accent)}
.ev-two{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
.ev-two img{width:100%;margin:0!important;border-radius:8px}
.ev-two span{display:block;text-align:center;font-size:.78rem;color:var(--foreground)!important;margin-top:.3rem}
</style>

<figure class="ev-fig">
<div class="ev-cmp" id="ev-cmp">
<img src="/assets/prism-vae/market_original.webp" alt="Street market at dusk, normal decode">
<img class="ev-top" src="/assets/prism-vae/market_tiled.webp" alt="The same picture decoded in tiles, with a brighter building on the left">
<span style="left:.5rem">Normal decode</span><span style="right:.5rem">Blended tiles</span>
</div>
<input type="range" min="0" max="100" value="50" aria-label="Move the divider between the two pictures" oninput="document.getElementById('ev-cmp').style.setProperty('--x', this.value + '%')">
<figcaption>One latent, decoded twice. Move the slider and watch the building on the left. Made at 4096 × 4096 with Looped Ideogram 4.6 dev, shown at 1400 px.</figcaption>
</figure>

## Table of contents

## The bug I shipped

When I released [Looped Ideogram 4.6 dev](https://huggingface.co/Patil/looped-ideogram-4.6-dev), I added an option to decode large pictures in overlapping tiles, so 4096 × 4096 would fit in memory. I checked for seams and saw none. The README said tiling "shifts contrast very slightly".

Then I measured it against a normal decode of the same latent:

| Size | Mean error of tiles | Largest error |
| --- | ---: | ---: |
| 1024 × 1024 (one tile) | 0 | 0 |
| 2048 × 2048 | 4.2 | 52 |
| 4096 × 4096 | 8.1 | 110 |

Errors are in color levels from 0 to 255. The 2048 row is the average of four pictures; the 4096 row is the picture above. That is not very slight.

## Why tiles change the colors

The VAE's decoder uses **GroupNorm** before almost every convolution. It takes the mean and spread of each group of channels over the *whole picture*, and uses them to rescale every pixel.

A tile has no whole picture. A tile of bright sky and a tile of dark market get different statistics, so each is rescaled differently. Blending the overlaps hides the edges between them, but not the difference itself. The error map shows the tiles clearly:

<figure class="ev-fig">
<div class="ev-two">
<div><img src="/assets/prism-vae/error_tiled.webp" alt="Error of blended tiles: large blocks of color" loading="lazy"><span>Blended tiles: 8.07 mean error</span></div>
<div><img src="/assets/prism-vae/error_prism.webp" alt="Error of PrismVAE: almost black" loading="lazy"><span>PrismVAE: 0.11 mean error</span></div>
</div>
<figcaption>Difference from a normal decode, multiplied by 8.</figcaption>
</figure>

## Strips instead of tiles

The fix is to change *what* gets split. Tiling splits the picture and runs the whole network on each piece. I split each **layer** instead:

1. Go over the layer's input once, strip by strip, and add up the statistics of the whole picture.
2. Go over it again. For each strip, normalize with those statistics and run the convolution, with one extra row above and below.

A 3 × 3 convolution only looks one pixel away, so the strips fit together exactly. There is nothing to blend.

Two more changes save memory:

- **Use one block of memory for everything.** The block is as large as the widest feature map, and every layer writes its strips over data that is no longer needed.
- **Use main memory.** The `low` mode keeps large maps in RAM and sends strips to the GPU.

And two made it faster:

- Once the statistics are known, group norm is the same formula as **batch norm in inference mode**, which PyTorch runs in a single step.
- Doubling every pixel and then running a 3 × 3 convolution is the same as **one 4 × 4 transposed convolution**, with 4 multiplications per output value instead of 9.

At 4096 × 4096, about half of the remaining time is a single attention layer. I tried shortcuts for it, such as letting it look at every second pixel. All of them changed the picture, so I left it alone.

## Results

NVIDIA L40S, bfloat16, one picture. Memory is the peak on top of the weights.

| Size | Normal decode | `fast` | `low` |
| --- | ---: | ---: | ---: |
| 1024 × 1024 | 158 ms · 2.4 GB | 84 ms · 0.7 GB | 99 ms · 0.6 GB |
| 2048 × 2048 | 742 ms · 9.5 GB | 424 ms · 2.2 GB | 1.3 s · 1.2 GB |
| 4096 × 4096 | not timed | 3.0 s · 8.5 GB | 9.0 s · 2.0 GB |

Both modes had the same mean error, 0.09 to 0.10 levels, on 16 pictures generated by the model. It is **not bit-identical**: single pixels differ by up to about 12 levels. That is bfloat16 rounding: against a full-precision decode, this decoder was off by 0.15 to 0.16 levels, and the normal bfloat16 decode by 0.14 to 0.15.

The whole pipeline barely gets faster, because decoding is a small part of it. The gain is memory, and correct colors at large sizes.

## ComfyUI was already doing this

While building a ComfyUI node, I found that ComfyUI 0.50 **already decodes this VAE in strips**, with its own fused GPU kernels. If your picture fits in memory, use its normal *VAE Decode*. It matched too, and at 4096 × 4096 it was a little faster than my node.

The difference shows when the picture does not fit. ComfyUI then falls back to tiles, and the color shift is back. The same 4096 × 4096 latent, stitched from four 2048 × 2048 ones, with less and less free GPU memory:

| Free GPU memory | ComfyUI VAE Decode | Prism node |
| --- | ---: | ---: |
| 10 to 14 GB | 3.1–3.5 s · error 3.4 | 3.7–4.0 s · error 0.01 |
| 4 to 8 GB | 11.3–12.5 s · error 7.4 | 9.3–16.2 s · error 0.01 |

The times are the range over three runs. With 4 to 8 GB free, my node took about 9.5 s in two runs and 16 s in the third, where it was slower than ComfyUI. So the gain is correct colors, not speed.

With 10 to 14 GB free, ComfyUI gave no out-of-memory warning, but its picture was still off by 3.4 levels. I have not found out why.

Here errors are measured against ComfyUI's own decode with enough memory. I limited the free memory on an L40S, so a real small card will have other times.

## What did not work: a looped decoder

My first plan was different. The looped model runs one shared block many times, so I tried a small decoder built the same way: one shared block, where every loop doubles the size of the picture.

I trained it against a version with separate weights for each step and the same amount of compute. Separate weights won at both sizes I tried (LPIPS on Kodak, lower is better):

| Decoder | Shared block | Separate weights |
| --- | ---: | ---: |
| Small | 0.165 | 0.137 |
| Medium | 0.133 | 0.099 |

These were short runs, one of each, so this is a hint and not proof. But sharing only saves weights, and a decoder's memory goes to feature maps. And no small decoder can promise the same picture as the original. Running the original better was the simpler answer.

## Use it

The weights are the original ones, copied from the Apache 2.0 [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). Ideogram 4.6 uses the same VAE: 248 of 251 tensors are identical, and the other three are not used when decoding Ideogram's latents.

**looped-diffusion**

```python
import torch
from looped_diffusion import LoopedDiffusionPipeline

pipe = LoopedDiffusionPipeline.from_pretrained(
    "Patil/looped-ideogram-4.6-dev", vae="Patil/PrismVAE", torch_dtype=torch.bfloat16
).to("cuda")
```

If you already use `enable_vae_tiling()`, update to 0.2 and it is fixed without any other change.

**diffusers**, with the one file `ideogram_decoder.py` from the [model repo](https://huggingface.co/Patil/PrismVAE):

```python
from ideogram_decoder import IdeogramDecoder

picture = IdeogramDecoder(pipe.vae)(latents)  # raw VAE latents -> -1..1
```

**ComfyUI**: clone [looped-diffusion](https://github.com/Tanmaypatil123/looped-diffusion) into `custom_nodes` and replace *VAE Decode* with **Prism VAE Decode (Low VRAM)**.

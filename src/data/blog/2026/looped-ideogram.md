---
title: "Looped Ideogram 4.6 dev: One Transformer Block, Run Thirteen Times"
author: Tanmay
pubDatetime: 2026-12-27T21:40:00Z
slug: looped-ideogram
featured: true
draft: false
tags:
  - diffusion
  - looped-transformers
  - weight-sharing
  - image-generation
description: "I replaced 13 of Ideogram 4.6 dev's 34 transformer blocks with one shared block that runs 13 times. The model is 27% smaller and still writes text, edits pictures and works up to 4096 x 4096."
ogImage: "https://www.tanmaypatil.com/looped-diffusion/assets/social.jpg"
---

**[Read the full paper page](https://www.tanmaypatil.com/looped-diffusion/)** · [Model](https://huggingface.co/Patil/looped-ideogram-4.6-dev) · [Code](https://github.com/Tanmaypatil123/looped-diffusion)

[![Pictures made by the looped model](https://www.tanmaypatil.com/looped-diffusion/assets/gallery.jpg)](https://www.tanmaypatil.com/looped-diffusion/)

_Made by the looped model. Picked by hand from my test._

## The idea

A diffusion transformer is a long stack of blocks, each with its own weights. In Ideogram 4.6 dev, the early blocks turned out to do nearly the same job. So I replaced blocks 1 to 13 with **one shared block that runs 13 times**, and gave each pass a small correction of its own.

![The original stores 34 blocks. The looped model stores 22 and runs one shared block 13 times.](https://www.tanmaypatil.com/looped-diffusion/assets/fig-architecture.svg)

## What came out

- **27% smaller:** 6.75B parameters instead of 9.28B, and 13.5 GB instead of 18.6 GB in bf16.
- **Same abilities:** it writes text, edits pictures and works at sizes up to 4096 x 4096.
- **Runs on a 24 GB card** without quantization, tested up to 2048 x 2048.
- **Not faster:** all 34 blocks still run, so it saves memory, not time.

## Did it lose quality?

I can't say that nothing was lost. On 400 prompts, three of six automatic scores rule out a loss of 5 points or more. The other three are too close to call, and people haven't judged the pictures yet.

The [paper page](https://www.tanmaypatil.com/looped-diffusion/) has the measurements behind each design choice, side-by-side pictures and the mistakes it makes.

_This is an unofficial, modified version of Ideogram 4.6 dev. It is not made or endorsed by Ideogram, and its license is non-commercial, with limits._

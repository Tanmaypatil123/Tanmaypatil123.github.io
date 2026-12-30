---
title: "KernelBench-Hard × Hermes Agent: Five Models Write Real GPU Kernels"
author: Tanmay
pubDatetime: 2026-10-13T20:05:59Z
slug: kernelbench-hermes-agent
featured: false
draft: false
tags:
  - gpu-kernels
  - benchmark
  - agents
  - hermes-agent
  - kernelbench
description: "Five open and frontier models, driven by Hermes Agent, writing real GPU kernels for all six KernelBench-Hard problems on an RTX PRO 6000."
ogImage: "https://www.tanmaypatil.com/kernelbench/og.png"
embed: kernelbench
---

Can a coding agent write a fast GPU kernel, and not just a correct one? I gave five models the six KernelBench-Hard problems, a terminal, and six practice runs per problem on a remote RTX PRO 6000. Then a hidden grader ran whatever they submitted.

**Correct is mostly solved: 29 of 30 kernels passed. Fast is not.** On two of the six problems, every model stays at 1–3% of what the GPU can do.

The runs are from 13–14 October 2026, with plain Hermes Agent and no extra skills. [All 30 kernels, the harness and the raw results are on GitHub](https://github.com/Tanmaypatil123/hermes-kernelbench).

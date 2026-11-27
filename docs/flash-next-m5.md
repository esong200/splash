# Flash-Next on the M5 Max

These measurements compare the fork with Homebrew Splash 1.7.3 on a 40-core M5 Max with 128 GB of unified memory running macOS 27.2.1.

## What the fork changes

- **Early context, all Flash-Next quants.** When every row in a prefill or decode step can attend to all its eligible blocks, Splash already omits ranking. The fork also skips computing and normalizing the unused queries, while still producing the same keys for later tokens.
- **Q6_K experts.** The M5 Max uses a 64-row Metal tile for eligible 2,048-row prefill steps. In one full-shape layer test, random routing took 9.24 ms with 32-row tiles and 8.17 ms with 64-row tiles. Pooled routing took 8.49 and 8.19 ms respectively. All 10,485,760 BF16 output values matched for each routing pattern.
- **Optional Neural Engine.** `--flash-ane-indexer` moves an eligible sparse indexer query projection to the Neural Engine during prefill. Metal remains the default. The option uses a separate persistent prompt cache. Dense 27B models use their existing prefill and decode paths.

## Measured chat performance

Each entry is the median of three measured requests of each kind after one warmup pair. TTFT runs from sending the HTTP request to receiving its first nonempty text chunk. Decode speed comes from the server’s completion log. All weights were already loaded. Splash used its default speculative verification policy. Flash-Next sometimes generated different text across runs with the same seed, which can change decode throughput.

### 3,830-token prompt, 8K context limit

| Model | Runtime | Fresh TTFT (s) | Follow-up TTFT (s) | Fresh decode (tok/s) | Follow-up decode (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Flash-Next Q5_K XL | Stock | 2.203 | 0.104 | 98.9 | 94.8 |
| Flash-Next Q5_K XL | Fork, Metal | 1.986 | 0.102 | 104.2 | 96.1 |
| Flash-Next Q6_K XL | Stock | 2.370 | 0.161 | 78.7 | 69.7 |
| Flash-Next Q6_K XL | Fork, Metal | 2.362 | 0.161 | 77.6 | 76.8 |
| Flash-Next Q6_K XL | Fork, ANE option on¹ | 2.343 | 0.156 | 85.2 | 83.2 |
| 27B GGUF Q8_K XL | Stock | 4.740 | 0.113 | 57.0 | 52.2 |
| 27B GGUF Q8_K XL | Fork | 4.503 | 0.116 | 56.7 | 51.6 |
| 27B MLX 6-bit | Stock | 5.052 | 0.125 | 68.8 | 56.8 |
| 27B MLX 6-bit | Fork | 4.338 | 0.115 | 69.1 | 64.1 |

¹ The 3,830-token run with the option enabled logged no Neural Engine query evaluation. Here it skipped the early dense chunk and the remaining sparse chunk did not have a supported projection size. Differences on this row therefore cannot be attributed to ANE offload. Stock and default-fork Q6 fresh TTFT differed by 8 ms.

Dense 27B uses the upstream FFN calibration. For MLX 6-bit it chose a 29% ANE share on stock and 44% on the fork. The corresponding shares for GGUF Q8 were 24% and 35%. All four runs recorded hundreds of evaluations. Treat the dense numbers as a regression check on one machine.

### 16,115-token prompt, 32K context limit

| Flash-Next Q6_K XL | Fresh TTFT (s) | Follow-up TTFT (s) | Fresh decode (tok/s) | Follow-up decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Stock | 10.096 | 0.149 | 84.0 | 91.4 |
| Fork, Metal | 9.891 | 0.153 | 82.7 | 87.4 |
| Fork, ANE option on | 10.923 | 0.184 | 56.5 | 83.0 |

The long run logged a successful 2,048-row Neural Engine projection during prompt processing. Enabling it added 1.03 s (10%) to fresh TTFT versus fork Metal. Decode still runs on Metal and the table reports the observed output rates for these sessions. The default Metal setting had the fastest fresh TTFT on this workload.

## Reproducing the workload

1. Start one runtime at a time with the same local weights and matching DFlash2 draft. Set `--language-only` and use one loopback client with the default speculative verification settings. Use `--max-context 8K` for the 145-line prompt and `--max-context 32K` for the 600-line prompt. Use a fresh prefix cache for each runtime. For Flash-Next the target profiles are UD-Q5_K_XL and UD-Q6_K_XL with incoai/Qwen3.8-Flash-Next-DFlash2. The dense profiles are Qwen3.8-27B-MLX-6bit and Qwen3.8-27B-UD-Q8_K_XL.gguf, both with incoai/Qwen3.8-27B-DFlash2.
2. Send four streaming requests to `/v1/chat/completions`, each immediately followed by its cached follow-up. Set `temperature=0`, `seed=314159`, `reasoning_effort="none"`, `max_tokens=64`, `ignore_eos=true` and `stream_options.include_usage=true`.
3. Generate the first user message for each round with the Python expression below. Use one letter per round, A through D. For the follow-up, retain that message, append the fixed assistant message `The functions use modular arithmetic.`, then the user message `Describe the role of modulo 257 in four sentences.` This keeps both inputs identical between runs even if generated answers differ.

```python
source = "\n".join(f"def tile_{i:03d}(x): return ((x + {i}) * 3) % 257" for i in range(lines))
prompt = letter + "\n" + source + "\nDescribe this Python code and its pattern in five sentences."
```

For 145 lines, each fresh request had 3,830 prompt tokens and each follow-up had 3,863 tokens with 3,808 cached. For 600 lines these counts were 16,115 and 16,148 with 16,096 cached. Every fresh request registered zero cached tokens. Discard round A and report the median of B–D for each metric.

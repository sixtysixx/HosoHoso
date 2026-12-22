# GLM-5.3-Flash speed

Back to the [model guide](glm-5-3-flash.md).

## Speed

`hosohoso-bench` on `GLM5.3-Flash-UD-IQ3_XXS.hosohoso`, RTX 5090 at 400 W with an RTX 5060 Ti at 180 W as `--gpu-mode peer`,

`--max-context 32768 -p 16384 -t conv,prose --seed 7`, one run, the routed experts 52.6% main card, 24.6% second card,

8.5% bus copy and 14.3% CPU over the decode fixtures:

| test | t/s |

| -------- | ---: |

| pp16384 | 1275 |

| tg conv | 35.2 |

| tg prose | 40.2 |

`GLM-5.3-Flash-NVFP4.hosohoso` on an RTX 5090 alone at 475 W, `-t conv,struct,prose -r 1 --seed 7`, decode only (its

prompt speed on the prompt path above is not measured here):

| test | t/s | ms a window |

| --------- | ---: | ----------: |

| tg conv | 16.6 | 60.2 |

| tg struct | 16.8 | 59.5 |

| tg prose | 19.0 | 52.6 |

Decode is bound by the experts that live in RAM, not by the card. On the NVFP4 pack a token is 58.1 ms of wall time,

17.9 ms of it kernels and most of the rest the host waiting behind expert copies: a token promotes 1.53 GiB over a bus

that sustains 18.6 GB/s, so collapsing the waits would not shorten a transfer, and capping the merged copy at 4 MB moved

placement toward the CPU and cost 0.7 ms a token, so a 12.58 MB expert goes in one transfer. What moves is host memory:

2.96 GB a token on that pack (1.36 GB read by the CPU pool, 1.6 GB over the link) at about 51 GB/s, and on the IQ3_XXS

pack with a peer about 700 MB of RAM-resident experts a token whichever path computes them, against about 55 GB/s of host

reads at the CPU's 88 W cap. That shared ceiling is why re-splitting the pool and the bus is flat (two thirds to the pool

is 9% slower), and why landing a promotion only at the lookup that reads it, starting promotions before the sum's gap or

a per-token claim cap of 256 all measured slower. Skipping the wait whenever a copy happened to have landed was faster,

but its placement, and so its sampled tokens, moved from run to run.

The CPU pool's share is the tier's second link, not a leak: `bus_count` hands half of the card's misses to the link and

half to the pool, and the copies the per-token claim cap refuses fall to the pool too. Its 108 experts a token on the

NVFP4 pack are about 3.4 ms of wall at the 15 workers the start picks; 4 workers cost 9.3 ms a token and 23 do not help.

Fusing the RMS norm with the q8_1 quantization behind it is exact and still not worth it: the barrier and the re-read of

the row inside the norm cost 0.9 ms a token more than the separate quantization launch they removed. `row_norm_parity`

keeps the check that the device LayerNorm is the host loop's bits.

A layer's projections of one input share one q8_1 quantization, and every reader of it runs before any product that

quantizes its own input into the same block; a product in between would hand the next reader another activation's

blocks.

## Not measured

`gpu-mode split`; idle sleep and wake; `--kv` alternatives; pictures; prompt skip. `--logprobs` with

`K` is refused: the session reads a window's rows for the perplexity gate (`copy_logits`) but does not

implement `row_logprobs`, so a request asking for `K` gets "this model keeps no logits".

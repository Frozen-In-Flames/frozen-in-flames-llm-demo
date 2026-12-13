# Frozen In Flames LLM live demo

Owned-architecture language model, own byte-level BPE tokenizer, random
initialization, trained only on Aries Hilton's corpus. No third-party base
model or dependency. This demo runs the v0.1.0 checkpoint entirely in the
browser: int8-quantized weights (17.4 MB), KV-cache inference, nothing sent
to a server.

Live: https://frozen-in-flames.github.io/frozen-in-flames-llm-demo/
Model: https://github.com/Frozen-In-Flames/frozen-in-flames-llm

Checkpoint sha256 ee428bff38c2b79749e5f350349be0fdb74a86385648bd1f9048965bac306b77
(17,308,032 parameters, 641,156 corpus tokens, val perplexity 30.5).
Measured locally in Node with real weights: 40 tokens generated at
10.5 tokens/sec. Coherence is limited at this size; samples are honest.

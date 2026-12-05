---
base_model: Amazon-FMR/Ergo
base_model_relation: quantized
license: other
license_name: amazon-ergo-open-weight-license
license_link: LICENSE.md
pipeline_tag: text-generation
language:
- en
tags:
- moe
- 2-bit
- imatrix
- argodrive
---

# Ergo 2-bit (Argodrive layout)

**This is not an Amazon release.** It is a re-quantized derivative of
[Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo), the 4-bit (MXFP4) release of Amazon Ergo: the
routed experts that calibration used least are re-quantized to about 2 bits with an importance matrix; the most used
experts and everything that is not a routed expert are exactly the released bytes. It is smaller and reads fewer
bytes per token than the release, and its outputs are measurably different from the release's (numbers below).
All credit for the model goes to Amazon; the license is Amazon's (below and in `LICENSE.md`).

> **Before you download 391 GiB:** this runs only on the Argodrive DS4 engine (CUDA on NVIDIA cards, Metal on Apple
> silicon with 128 GB). The expert layout is not GGUF, so llama.cpp, vLLM and transformers cannot load it.
> Hugging Face's parameter count (23B) covers only the safetensors files, i.e. the non-expert tensors; with the expert
> files in `experts/` this is the full 1.1-trillion-parameter Ergo.

| | Amazon-FMR/Ergo (MXFP4) | this variant |
|---|---|---|
| Size | 583 GiB | 390.9 GiB |
| Routed experts | 16,128 x MXFP4 (34 MiB each) | 3,226 MXFP4 as released + 12,902 with up IQ2_XXS / down Q2_K (18.75 MiB each) |
| Everything else (attention, shared experts, routers, norms, embedding, head) | as released | the same bytes |

## Quality against the release

Measured with the same engine on prompts that calibration did not see (11,506 positions of chat transcripts: code
review, agent tool use, prose tasks, translation, maths and science, long context; and 933 tokens of plain English
prose): per position, the KL divergence of the next-token distribution from the release's, how often the
most likely next token is the release's, and perplexity.

| | Size | Plain prose perplexity | KL from the release, positions the model writes | Same most likely next token |
|---|---|---|---|---|
| Amazon-FMR/Ergo (MXFP4, the release) | 583.0 GiB | 4.904 | 0 | 100 % |
| the smallest change at all (one rarely used expert in 2 bits) | 583.0 GiB | 4.903 | 0.028 | 97.0 % |
| every routed expert in 2 bits | 342.8 GiB | 5.354 (+9.2 %) | 0.232 | 87.8 % |
| the most used 10 % as released | 366.8 GiB | 5.276 (+7.6 %) | 0.173 | 89.1 % |
| **the most used 20 % as released (this repository)** | **390.9 GiB** | **5.183 (+5.7 %)** | **0.158** | **89.4 %** |
| the most used 30 % as released | 414.9 GiB | 5.145 (+4.9 %) | 0.139 | 90.7 % |

The second row is the floor: this model's routing is sensitive enough that changing one rarely used expert already
moves the distributions at uncertain positions; a variant's cost is what it adds over that row. "Positions the model
writes" leaves out the positions whose next token the chat template supplies. Over all positions the KL of this
repository's variant is 0.187 and the most likely token is the same at 88.7 %.

Replies read side by side with the release's (code, arithmetic, translation, a short story) were correct and close
to the release's; once, in the reasoning before a short story, a stray word in another script appeared.

### On the ds4 project's hosted-continuation test

The ds4 project scores its own 2-bit GGUF of Ergo (343 GiB, every routed expert IQ2_XXS / Q2_K) against answers
from the hosted Ergo model: 112 prompts, 2,591 answer tokens. Run with the same prompts and its definitions (our
engine; its row as it publishes it, measured with its own engine):

| | Size | Answer perplexity (hosted model: 1.040) | Same first-choice answer token as the hosted model |
|---|---|---|---|
| Amazon-FMR/Ergo (MXFP4, the release), our engine | 583.0 GiB | 1.058 | 98.7 % |
| **this repository**, our engine | **390.9 GiB** | **1.140** | **96.7 %** |
| the ds4 project's 2-bit GGUF, its engine (published) | 343 GiB | 1.292 | 93.7 % |

The engines differ, and this variant is 14 % larger than that GGUF; the comparison is of the two published files as
each project runs them, not of the two quantization methods.

## Running it

The layout is not GGUF: a routed expert's two matrices may be of different types from its neighbours', which GGUF's one
type per tensor cannot express. It runs with the Argodrive engine for Ergo, with the experts read from one or more
drives as the router asks for them: on NVIDIA cards `ds4-ergo-cuda MODEL_DIR --ids ... --tp --tp-dense own`, and on a
Mac with Apple silicon and 128 GB `ds4-ergo MODEL_DIR --ids ... [--mirror DIR]` (or `tools/ergo/ergo_chat.py MODEL_DIR
"question"`).
Source, the layout's specification and how this build was made: the
[Ergo README, "The 2-bit variant"](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1/blob/main/tools/ergo/README.md#the-2-bit-variant)
in the Argodrive DS4 repository (which also runs Kimi K3.1, DeepSeek V4.1 and Qwen).

Measured on two NVIDIA RTX PRO 6000 Blackwell Max-Q cards (96 GB each) with the experts read from one storage array (about 22-26 GiB/s) as
the router asks for them, a 65-token chat prompt and 47 tokens generated from a cold start, the release and this
variant in the same session:

| | GiB read from storage per generated token | Generation | With the drafter (Amazon-FMR/Ergo-dspark) |
|---|---|---|---|
| Amazon-FMR/Ergo (MXFP4) | 3.30 | 5.2 tok/s | 5.8 tok/s |
| this variant | 1.54 | 7.9 tok/s | 11.3 tok/s |
| every routed expert in 2 bits | 0.71 | 11.7 tok/s | 15.2 tok/s |

A card's memory holds 1.8 times as many 2-bit experts, and they are read in 55 % of the time. With the experts on
slower storage the gain is smaller: speed here is mostly reading.

On a **MacBook Pro M5 Max (128 GB)**, the same chat, 60 GiB for experts in memory, the internal SSD plus up to two
Thunderbolt 5 NVMe drives, cold / repeated (4 December 2026):

| drives | Amazon-FMR/Ergo (MXFP4) | this variant | every routed expert in 2 bits |
|---|---|---|---|
| 1 | 1.43 / 1.52 tok/s | 2.13 / 2.27 tok/s | 3.10 / 3.32 tok/s |
| 2 | 1.99 / 2.09 tok/s | 2.85 / 3.00 tok/s | 3.91 / 4.14 tok/s |
| 3 | 2.40 / 2.51 tok/s | **3.14 / 3.27 tok/s** | 4.05 / 4.24 tok/s |

The Metal engine's 2-bit products give exactly the results of the documented CPU order, and its replies stay as close
to the CUDA engine's as the release's do. The Mac holds fewer experts in memory than two cards (60 GiB against
147 GiB), so a token still reads 4.3 GiB of this variant there.

## How it was made

- Importance: the CUDA engine ran the release on 80,758 tokens of calibration prompts in Ergo's chat format
  (reasoning on and off; source-code review, agent transcripts with tool calls, prose tasks, translation, maths and
  science questions, long context; several languages), built from the ds4 project's imatrix dataset, and summed for
  every routed expert the squares of its up matrix's input columns and of its down matrix's input columns, the latter
  weighted by (route weight / rms of the expert's output)^2, since each expert's output passes its own RMSNorm.
  16,126 of the 16,128 experts were reached; the most used 10 / 20 / 30 % of experts take 35 / 52 / 64 % of all
  expert uses.
- Which experts stay as released: the 20 % with the most calibration tokens (52 % of all expert uses).
- The others: the released MXFP4 values decoded to float and re-quantized with GGML's IQ2_XXS (up) and Q2_K (down)
  algorithms (the ds4 project's `quants.c`), each input column weighted by its importance. Measured over the whole
  model with every expert in 2 bits, the importance matrix lowers the divergence from the release by a quarter (mean
  KL on the positions the model writes 0.232 against 0.305 without it; plain-text perplexity +9.2 % against +12.2 %).

## Files

- `model-*.safetensors`, `model.safetensors.index.json`: every tensor of the release except the routed experts, byte
  for byte.
- `experts/layer-01.bin` .. `experts/layer-63.bin`, `experts/index.json`: the routed experts; the index gives each
  expert's two types and where its bytes are, with its calibration tokens and its 2-bit error.
- `config.json`, tokenizer files and `chat_template.jinja`: as released.

## License

Amazon Ergo is licensed under the Amazon Ergo Open-Weights License, reproduced in full below and in `LICENSE.md`,
including its Acceptable Use Policy (Exhibit A). This derivative is distributed under the same license; its
conditions (including section 3, on Model as a Service businesses above US$20,000,000 in revenue) apply to it as to
the original. Use of this model must comply with the Acceptable Use Policy.

# Amazon Ergo Open-Weights License

Amazon hereby grants permission, free of charge, to any person (the “Licensee”) accessing or obtaining a copy of this model and associated documentation, including the model weights and configuration files (the “Model”), to use, run, deploy, copy, fine-tune or otherwise modify, merge, publish, distribute, sublicense, and/or sell copies of the Model, and permit persons to whom the Model is furnished to do the same, subject to the following conditions:

1. Licensee shall include this license in all copies or substantial portions of the Model.

2. Licensee's use of the Model must comply with all applicable laws, rules, and regulations and adhere to the Acceptable Use Policy attached as Exhibit A.

3. If Licensee or any of its affiliates operates a Model as a Service business (defined below), and the aggregate gross revenue of Licensee and its affiliates exceeds US$20,000,000 (or the equivalent in other currencies) during any consecutive 12 month period, Licensee must enter into a separate written agreement with Amazon before offering the Model or any customized versions as part of that Model as a Service business. **“Model as a Service business”** means providing third parties with access to artificial intelligence models for inference or fine-tuning, via API or hosted endpoint, where the third parties control the inputs and/or training data provided to, and receive the outputs of, such models. This Section 3 does not apply to (a) Licensee's internal use, research, or any commercial activity that is not part of a Model as a Service business, or (b) Licensee's use of the Model as a component to power features of the Licensee's own product or service that is not part of a Model as a Service business.

4. Licensee must not use, or facilitate others to use, Amazon Ergo to attempt to reverse engineer or reconstruct the data used to train Amazon Ergo

5. To the maximum extent permitted by applicable law, the Model and any outputs are provided on an "as is" basis, without warranty of any kind, express of implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. Licensee is solely responsible for determining the appropriateness of using or redistributing the Model and any outputs and assumes any risks associated with its use of the same.

6. In no event and under no legal theory, whether in tort (including negligence), contract, or otherwise, unless required by applicable law (such as deliberate and grossly negligent acts) or agreed to in writing, will Amazon or its affiliates be liable to Licensee for damages, including any direct, indirect, special, incidental, or consequential damages of any character arising as a result of this license or out of the use or inability to use the Model (including but not limited to damages for loss of goodwill, work stoppage, computer failure or malfunction, or any and all other commercial damages or losses), even if such Licensee has been advised of the possibility of such damages.

“Amazon” means Amazon Media EU S.à r.l. if Licensee is located in the EEA, Switzerland, or United Kingdom, and Amazon.com Services LLC if Licensee is located anywhere else.

## EXHIBIT A - Acceptable Use Policy

Dated: December 1, 2026

This Policy applies to Licensee's use of Amazon Ergo including any customized versions.

### Prohibitions.

Licensee may not use, or facilitate or allow others to use, Amazon Ergo:

- for any illegal or fraudulent activity;
- for intentional disinformation or deception;
- to violate the rights or privacy of others, including by unlawful tracking, monitoring, and identification;
- to threaten, incite, promote, facilitate, or actively encourage violence, terrorism, suicide, self-harm, or other serious harm;
- for harm or abuse of a minor, including grooming and child sexual exploitation or the creation of any content that promotes or facilitates the same;
- to harass, harm, abuse, or encourage the harm of individuals or specific groups;
- to violate the security, integrity, or availability of any user, network, computer or communications system, software application, or network or computing device;
- to infringe or misappropriate the intellectual property rights of others;
- to distribute, publish, send, or facilitate the sending of unsolicited mass email or other messages, promotions, advertising, or solicitations (or “spam”);
- to intentionally circumvent safety measures or model alignment to enable model functionality disabled by Amazon or that otherwise violates this Policy.

### Responsible AI Requirements

It is Licensee's obligation to ensure that Amazon Ergo is used and deployed in a safe and responsible manner with appropriate additional guardrails for its use case. Amazon Ergo is not intended for individuals under the age of 18. It is Licensee's duty to disclose the risks associated with its use of Amazon Ergo to end users.

Licensee and its end users are responsible for all decisions made, advice given, actions taken, and failures to take action based on use of Amazon Ergo. Output generated by a machine learning model is probabilistic, and generative AI may produce inaccurate or inappropriate content. Outputs should be evaluated for accuracy and appropriateness for each use case.

Amazon Ergo is not intended to be used for any prohibited practices under the EU AI Act or other applicable laws, and is not intended, designed, or validated for any use classified as high-risk under Article 6 of the EU AI Act.

If Licensee or its end users use Amazon Ergo to make consequential decisions, Licensee must evaluate the potential risks of its use case and implement appropriate human oversight, testing, and other use case-specific safeguards to mitigate such risks. Consequential decisions include those impacting a person’s fundamental rights, health, or safety (e.g., medical diagnosis, judicial proceedings, access to critical benefits like housing or government benefits, opportunities like education, decisions to hire or terminate employees, or access to lending/credit, and providing legal, financial, or medical advice).

It’s Licensee's responsibility to ensure compliance with any laws, rules, and regulations applicable to its use of Amazon Ergo including by providing any legally adequate notices and obtaining any necessary consents.

# Fine-tuning a GGUF model with llama.cpp

This executable training mechanics demonstration was prepared on 2026-10-28.
It uses a new synthetic dataset and does not reconstruct a historical training
corpus or establish which tool was used in earlier experiments.

## What is being trained

GGUF is a container format. Its tensors can contain floating-point or quantized
weights. The native `llama-finetune` example supports an experimental FP32 path.
This demonstration trains all weights of the small Stories260K Llama model and
then quantizes the result to Q4_0 for inference. It does not backpropagate through
the packed Q4_0 weights and does not train a LoRA adapter.

The tiny model fits the available CPU environment. It is a test of the training,
serialization and deployment process, not evidence that a 2B or 8B medical intake
model has been successfully adapted. The documentation reports Llama 3.2 1B
training in a 24 GB setup; this is not a universal memory requirement.

## Historical evidence

The official llama.cpp documentation at commit
[`88c125f2acce0e25e5fc8481ab0681415fc64a10`](https://github.com/ggml-org/llama.cpp/commit/88c125f2acce0e25e5fc8481ab0681415fc64a10)
is dated 2025-05-26 and already describes FP32 GGUF fine-tuning:
[historical training README](https://github.com/ggml-org/llama.cpp/blob/88c125f2acce0e25e5fc8481ab0681415fc64a10/examples/training/README.md).
Thus this technical route existed in 2025. It does not establish the tool used
in any earlier project.

The current example contains a real optimizer and training loop, followed by
model serialization. See
[`finetune.cpp`](https://github.com/ggml-org/llama.cpp/blob/604cc430239c76ff636c443e3400bf552b750421/examples/training/finetune.cpp).

## Reproduce

Requirements: Git, CMake, a C/C++ compiler, Python with NumPy, network access for
the initial downloads, and several GB of build memory. Build CPU-only, including
on a Mac: disable Metal for this training example. Training itself uses no remote
API. These commands create a fresh local checkout and outputs.

```bash
git clone https://github.com/ggml-org/llama.cpp.git llama-training
git -C llama-training checkout 604cc430239c76ff636c443e3400bf552b750421

cmake -S llama-training -B llama-training/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build llama-training/build --parallel 2 \
  --target llama-finetune llama-quantize llama-perplexity llama-completion

curl -L --fail -o stories260K-f32.gguf \
  https://huggingface.co/ggml-org/test-model-stories260K/resolve/main/stories260K-f32.gguf

python3 experiments/gguf-finetuning-demo/generate_dataset.py
python3 experiments/gguf-finetuning-demo/run_demo.py \
  --source llama-training --model stories260K-f32.gguf \
  --output /tmp/intake-training-demo
```

The runner verifies the source revision and model SHA256. Results contain the
actual command lines, exit codes, timings, artifact hashes, tensor changes, and
held-out perplexities. A reduced perplexity measures next-token prediction of
the serialized stream, including prompts. It is not JSON correctness or successful
completion of the intake task. Eight chunks per held-out split are scored.

The core commands, from the directory containing the built binaries and data:

```bash
./llama-finetune \
  -m stories260K-f32.gguf -f train.txt -o intake-f32.gguf \
  -c 128 -b 128 -ub 128 -t 2 -ngl 0 --flash-attn off \
  --epochs 2 --learning-rate 0.0001 --val-split 0

./llama-quantize intake-f32.gguf intake-q4_0.gguf Q4_0

./llama-completion -m intake-q4_0.gguf \
  -p 'USER: I am 40 years old. ASSISTANT:' -n 64 -c 256 -t 2
```

For a supported larger model, start with the original floating-point weights,
convert them to F32 GGUF, and budget for training memory before running the
equivalent experiment. Converting an already quantized checkpoint to F32 does
not recover precision lost during quantization. Model architecture, tokenizer,
context length and operator support must be checked separately. A successful
Stories260K test is not a test of Granite support.

## Synthetic dataset

`generate_dataset.py` generates 60 wholly fictional profiles and conversations:
36 training, 12 validation, and 12 test cases. Each complete conversation stays
in one split. Six categories cover complete information, missing units,
corrections, refusal, follow-up questions and treatment requests outside scope.

The new simplified contract collects `age_years`, `height_cm`, and `weight_kg`,
with `current_info`, `missing_info`, `status`, and `response`. It is inspired by
the earlier agent workflow, but it is not its original schema or dataset.
No clinical diagnoses, treatment recommendations or real patient records are
used. The same generation templates appear across splits, so these splits do
not establish generalization to new conversation styles.

The JSONL files preserve message roles for future SFT. Their `.txt` exports
contain literal `SYSTEM:`, `USER:`, and `ASSISTANT:` labels. The native example
trains a next-token stream with overlapping context windows. It does not apply
an assistant-only loss mask, and a window can cut across a conversation. For
instruction fine-tuning of a useful intake model, use the matching chat template,
assistant-only loss where supported, sufficiently long context, and separate
checks of structured outputs and multi-turn state.

## Flower is a proposed next experiment

Flower is not run by this demonstration. A proposed implementation is:

1. Give each simulated client a disjoint set of synthetic profiles and the same
   base model, tokenizer, LoRA configuration and initial adapter.
2. Use PyTorch, Transformers and PEFT for local LoRA updates. Only compatible
   adapter tensors participate in aggregation; keep base weights frozen.
3. Use Flower to distribute adapters, invoke local training, and aggregate
   matching client adapter parameters with FedAvg as a baseline.
4. Repeat rounds and evaluate on held-out profiles, including missing-unit and
   refusal cases. Track communication and client runtime as well as task quality.
5. Export a compatible adapter with `convert_lora_to_gguf.py`, or merge it into
   the original floating-point base and convert/quantize the merged model.
   Evaluate again in llama.cpp. Verify fllama adapter support before choosing
   separate-adapter deployment in Flutter.

This is consistent with the official
[FlowerTune LoRA/FedAvg example](https://flower.ai/docs/examples/flowertune-llm-general-nlp.html)
and [llama.cpp adapter converter](https://github.com/ggml-org/llama.cpp/blob/604cc430239c76ff636c443e3400bf552b750421/convert_lora_to_gguf.py).
Flower coordinates learning; it does not make the Flutter llama.cpp inference
runtime trainable. Start with server-side client simulation. Training on phones
and the privacy of transmitted updates require separate evidence. Federated
updates can leak information; keeping raw conversations local is not a full
privacy guarantee.

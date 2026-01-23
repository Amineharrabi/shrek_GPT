# GPT-2 Shrek Chaos   
*A deliberately unhinged fine-tuning, sparsification, and over-quantization experiment*
Watch the youtube video :
https://www.youtube.com/watch?v=a7TOameRqoY&lc=UgyGtYllCQmebNPY0iB4AaABAg
<img width="640" height="420" alt="image" src="https://github.com/user-attachments/assets/4f14304b-2ccd-46cb-a998-ebc03fd0b291" />


This notebook fine-tunes **GPT-2** on a small custom meme-style corpus (Shrek text + shitposts), then **brutally compresses it** using:
- 4-bit quantization (bitsandbytes)
- Random weight sparsification
- GGUF export + Q2_K quantization for `llama.cpp`

The end result is a **tiny, chaotic language model** that technically works, but mostly exists as an experiment in how far you can push GPT-2 before it loses its mind.

---

## What this notebook does (step-by-step)

### 1. Environment setup
Installs all required libraries:
- `transformers`, `datasets`, `torch`
- `bitsandbytes` (4-bit quantization)
- `peft`, `accelerate`
- `torch-pruning` (not used yet, but planned)
- `llama.cpp` toolchain
- GGUF + SentencePiece tooling

>  This notebook assumes **Google Colab** or a similar Linux environment.

---

### 2. Dataset construction
Two text files are merged:
- `shrek.txt`
- `shitposts.txt`

They are concatenated into:
### 3. Tokenization
- Uses the **GPT-2 tokenizer**
- Pads with EOS token
- Truncates sequences to **128 tokens**
- Plain causal language modeling (no MLM)

This keeps VRAM usage low and training fast.

---

### 4. Fine-tuning GPT-2
Model:
- `gpt2` (124M parameters)

Training setup:
- Epochs: `2`
- Batch size: `4`
- Gradient accumulation: `4`
- Effective batch size: `16`
- FP16 enabled
- Learning rate: `3e-4`
- This stage **actually trains** the model.

---

### 5. 4-bit quantized reload (NF4)
The trained model is reloaded using **bitsandbytes**:

- 4-bit NF4 weights
- Double quantization
- FP16 compute

This drastically reduces VRAM usage for inference.

---

### 6. Random weight sparsification (VERY destructive)
Each `nn.Linear` layer gets **50% of its weights zeroed out randomly**:

```python
weighsToSparce = 0.5

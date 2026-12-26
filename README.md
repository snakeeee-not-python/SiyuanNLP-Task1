# SiyuanNLP • Task 1 · Phase 2

This repository contains the R461-A inference implementation and the [technical report](technical_report.pdf) for AIGCTrustDetect 2027. The task is to label each document as human-written (0), directly generated (1), or refined (2).

## Reproduction

Use Python 3.11, an NVIDIA GPU with BF16 support and 24 GB of memory, and two environments. Run each stage as a separate process from the repository root to release GPU memory. The following examples use Linux and CUDA 12.4 compatible drivers.

```bash
python3.11 -m venv .base
python3.11 -m venv .direct
for env in .base .direct; do
  "$env/bin/python" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  "$env/bin/python" -m pip install numpy==2.4.3 sentencepiece==0.2.1
done
.base/bin/python -m pip install transformers==4.51.3 tokenizers==0.21.2 safetensors==0.6.2
.direct/bin/python -m pip install transformers==5.4.0 tokenizers==0.22.2 safetensors==0.7.0
```

### Input and models

Get [the official Phase 2 input](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json) and see the [organizers' task page](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1) for the data description. Place testp2.json in the working directory. Use the original text and identifiers.

The [asset manifest](assets.json) lists relative paths, byte sizes and SHA-256 hashes for the model files. The trained checkpoints are separate from this code release. Exact reproduction requires the team's adapters.zip containing 16 trained tensor files and gate48.npz. Request this bundle from SiyuanNLP for verification and unzip at the repository root, preserving the runs/ tree. The base weights alone are insufficient.

| Backbone | Destination |
| --- | --- |
| [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) | models/r13/q3base |
| [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) | models/r13/q3b8 |
| [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base/tree/1001bb4d826a52d1f399e183466143f4da7b741b) | runs/r105/day321/q346 |
| [mDeBERTa-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base/tree/a0484667b22365f84929a935b5e50a51f71f159d) | models/r13/mdeberta |
| [XLM-R base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) | models/r13/xlmr |
| [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) | models/e5-small |

For the 8B reader the first two shards, the original model index and config are sufficient. Copy the index to index.json. For Qwen3.5 the full original shards and their original index can replace the compact text20.safetensors and its custom index. The loader selects the first 20 text blocks, embeddings and normalization tensors. For mDeBERTa, convert the original weights locally.

```python
from pathlib import Path
import torch
from safetensors.torch import save_file
d = Path('models/r13/mdeberta')
s = torch.load(d / 'pytorch_model.bin', map_location='cpu', weights_only=True)
save_file({k: v.contiguous().clone() for k, v in s.items()}, str(d / 'weights.safetensors'))
```

### Generate the JSON

```bash
.base/bin/python predict.py reference testp2.json
.direct/bin/python predict.py direct testp2.json
.direct/bin/python predict.py gate testp2.json
.base/bin/python predict.py lm testp2.json
.base/bin/python predict.py finish testp2.json --output prediction.json
```

The reference stage computes the original decision and two generation margins. The direct stage scores all texts. The gate and language-model stages score only records whose decision can change. The finish stage uses [the fixed configuration](config.json) and [decision function](fusion.py). It checks ID order and label validity before writing the UTF-8 array. The expected output has 1,000 records. GPU kernels and batch arithmetic can cause small numerical differences near decision boundaries.

Cache files are keyed by input and configuration. Use a fresh cache directory via the same --cache argument in all five commands after changing code or model files. Do not publish the cache or task inputs.


## Verify the text features

Run `.base/bin/python audit_rules.py /path/to/train.json` on the organizers' original grouped training JSON. This needs only NumPy. It reports the numerator, denominator and rate by writing class for the punctuation union and its four components, script and language routes, quotation cues, and the feature families contributing to the continuous narration score. Add `--topics` with the multilingual E5 files installed to include narrative routing and the prose-review subset.

The punctuation union fires on a hash, two adjacent ASCII sentence marks, at least two asterisks, or at least two underscores. For a reference decision outside the direct-generation class, it fixes the editing margin on the refined side. Language and style cues modify margins and reader selection. See the functions marks, cues, voice, style_amount and narrative in src/predict198.py and src/predict212.py. The audit calls those same functions. It does not tune any parameters.

license: apache-2.0
language:
- en
- zh
- fr
- es
- pt
- de
- it
- ru
- ja
- ko
- vi
- th
- ar
pipeline_tag: text-generation
tags:
- chat
library_name: transformers
---

# Qwen2.5-7B-Instruct-1M

[![Qwen Chat](https://img.shields.io/badge/%F0%9F%92%9C%EF%B8%8F%20Qwen%20Chat%20-536af5)](https://chat.qwenlm.ai/)

Qwen2.5-1M is the long-context version of the Qwen2.5 series, supporting a context length of up to **1 million (1M) tokens**. Compared to the Qwen2.5 128K version, Qwen2.5-7B-Instruct-1M shows significant performance improvements on long-context tasks while maintaining strong performance on short tasks.

## Model Specifications

| Attribute | Detail |
|-----------|--------|
| Model Type | Causal Language Model |
| Training Stages | Pre-training + Post-training |
| Architecture | Transformer with RoPE, SwiGLU, RMSNorm, and Attention QKV bias |
| Parameter Count | 7.61B (non-embedding parameters: 6.53B) |
| Number of Layers | 28 |
| Attention Heads | GQA: 28 for Q, 4 for KV |
| Context Length | Full **1,010,000 tokens**, generation up to 8,192 tokens |
| License | Apache-2.0 |

## Performance

### Long-Context Tasks

In the **1M-token “Passkey Retrieval”** test, Qwen2.5-1M models accurately retrieve hidden information from million‑token documents.

On more complex long-context benchmarks (RULER, LV‑Eval, LongbenchChat):
- **They significantly outperform the 128K version** – especially on tasks exceeding 64K in length.
- **Performance advantage is clear**: Qwen2.5‑14B‑Instruct‑1M not only beats Qwen2.5‑Turbo but also consistently outperforms GPT‑4o‑mini on several datasets.

### Short-Sequence Tasks

Qwen2.5‑7B‑Instruct‑1M performs on par with its 128K counterpart on short-text tasks, ensuring that basic capabilities are not compromised by the extended context support.

## Deployment Recommendations

### Recommended Framework

We **strongly recommend deploying with a customised version of vLLM** that integrates sparse attention and length extrapolation methods. This ensures high efficiency and accuracy on long-context tasks. The framework delivers **3× to 7× speedups** when processing 1M‑length inputs.

### Other Frameworks

You can also use any framework that previously supported Qwen2.5, but for sequences longer than **262,144 tokens**, accuracy degradation may occur.

## Requirements

Qwen2.5 is integrated into the latest Hugging Face `transformers` library. We recommend using the most recent version of `transformers`. With `transformers < 4.37.0`, you will encounter the following error:

```text
KeyError: 'qwen2'
```

## Quick Start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-7B-Instruct-1M"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

prompt = "Give me a short introduction to large language model."
messages = [
    {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=512
)

generated_ids = [
    output_ids[len(input_ids):]
    for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
]

response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
print(response)
```

## Try It Online

- [Hugging Face Demo](https://huggingface.co/spaces/Qwen/Qwen2.5-1M-Demo)
- [ModelScope Demo](https://www.modelscope.cn/studios/Qwen/Qwen2.5-1M-Demo)
- [Qwen Chat](https://chat.qwenlm.ai/) – an AI assistant based on the Qwen series, supporting chat, coding, search, image & video generation, and more.

## Additional Resources

- [Official Blog](https://qwenlm.github.io/blog/qwen2.5-1m/)
- [GitHub Repository](https://github.com/QwenLM/Qwen2.5)
- [Technical Report](https://huggingface.co/papers/2501.15383)
- [Documentation](https://qwen.readthedocs.io/en/latest/)

## Citation

If you use Qwen2.5-1M in your research, please cite the technical report:

```bibtex
@misc{qwen2.5-1m-technical-report,
  title={Qwen2.5-1M Technical Report},
  author={Qwen Team},
  year={2025},
  url={https://huggingface.co/papers/2501.15383}
}
```

Feel free to use this translated version directly in your repository. If you have any additional sections (e.g., custom finetuning instructions, local deployment tips, or evaluation results), you can append them after the “Quick Start” section.

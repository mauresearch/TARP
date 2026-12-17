# Data and third-party notices

The MIT license at the repository root applies to the original TARP software.
It does not relicense third-party datasets, their source text, or model weights.

## HotpotQA

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan
Salakhutdinov, and Christopher D. Manning. *HotpotQA: A Dataset for Diverse,
Explainable Multi-hop Question Answering.* EMNLP 2018.
Source: <https://hotpotqa.github.io/>; paper:
<https://aclanthology.org/D18-1259/>.

The question/answer subset, supporting-title annotations and associated
Wikipedia paragraph corpus are derived from HotpotQA, distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The redistributed files sample, pool and normalize the source dataset and
reorder questions for the experiments. HotpotQA-derived data remain under
CC BY-SA 4.0, including the corresponding derived portions of mixed traces.

## GSM8K

Karl Cobbe et al. *Training Verifiers to Solve Math Word Problems.* 2021.
Source: <https://github.com/openai/grade-school-math>; paper:
<https://arxiv.org/abs/2110.14168>. The original OpenAI MIT notice is included
in [licenses/GSM8K-LICENSE.txt](licenses/GSM8K-LICENSE.txt).
The task files extract final numeric answers and shuffle the original test set.

## Model weights and software dependencies

Model weights are not included. Qwen2.5 model weights and related tokenizer
files retain their upstream terms. Obtain the appropriate model variant
from the upstream provider and comply with its license. Ollama and the
Python libraries retain their respective upstream licenses.

The benchmark trace and output files include model-generated outputs and
may contain derivative data from the datasets above; those portions retain
the applicable source terms.

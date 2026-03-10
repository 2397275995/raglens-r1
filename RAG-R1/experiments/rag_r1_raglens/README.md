# RAG-R1 × RAGLens：SAE 稀疏特征注入 RL 奖励的新实验（Idea 3）

这个实验把 `RAG-R1` 的 outcome-based RL 奖励（如 HotpotQA 的 EM）与 `RAGLens` 的 SAE 幻觉分数结合，形成新的奖励函数，用于鼓励 **低幻觉** 的多查询推理路径。

## 核心奖励

- 设 **原奖励**：`r_base`（例如 EM：正确=1，错误=0）
- 设 **幻觉概率**：`h ∈ [0, 1]`（由 `RAGLens.predict_proba()` 给出，越大越“更可能幻觉”）
- 组合方式（两种可选）：
  - **add**：`r = r_base + λ * (1 - h)`
  - **mul**：`r = r_base * (1 - h)`

## 你会得到什么

- 新的 PPO 入口：`experiments/rag_r1_raglens/main_ppo_raglens.py`
- 新的奖励管理器：`experiments/rag_r1_raglens/reward_manager_raglens.py`
- RAGLens detector 的保存/加载封装：`experiments/rag_r1_raglens/raglens_detector.py`
- 一份示例配置：`experiments/rag_r1_raglens/config/ppo_trainer_raglens.yaml`

## 快速开始（骨架跑通）

1) 启动检索（按原项目方式）：

```bash
cd rag-r1/RAG-R1
python start_retrieval.py
```

0)（可选，但推荐）安装本实验的增量依赖：

```bash
pip install -r experiments/rag_r1_raglens/requirements_extra.txt
```

1.5) 训练并导出 `RAGLensDetector` checkpoint（只做一次）

准备一个 `train.jsonl`，每行包含：

- `input`: prompt/问题（字符串）
- `output`: 模型输出（字符串）
- `label`: 0/1（0=忠实，1=幻觉）

然后运行：

```bash
python experiments/rag_r1_raglens/export_detector_ckpt.py ^
  --train_jsonl path/to/train.jsonl ^
  --out_ckpt path/to/raglens_detector.pkl ^
  --llm_name meta-llama/Llama-3.2-1B ^
  --sae_name EleutherAI/sae-Llama-3.2-1B-131k ^
  --hookpoint layers.6.mlp
```

2) 启动 PPO（使用本实验入口 + 配置）：

```bash
cd rag-r1/RAG-R1
python experiments/rag_r1_raglens/main_ppo_raglens.py --config-name ppo_trainer_raglens
```

> 说明：该入口仍然使用 veRL 的 Ray Trainer；你需要按原项目准备好 RL 数据与检索服务。

## 需要你提供/确认的两件事（最关键）

1) **RAGLens detector checkpoint**

RAGLens 原仓库只提供 `fit/predict`，没有内置 save/load。这里我们新增了一个轻量 checkpoint：

- `top_k_indices`（互信息筛选后的特征索引）
- `clf`（ExplainableBoostingClassifier）
- 以及必要的 meta（hookpoint/top_k 等）

你可以：
- **方案 A（推荐）**：先在 `RAGLens/` 里 fit 好 detector，然后用本实验提供的 `save()` 导出 checkpoint
- **方案 B**：直接在 PPO 运行时 `fit()`（耗时大，不建议）

2) **hookpoint / SAE 与 LLM 对齐**

RAGLens 的 SAE 需要与用于打分的 LLM 对齐（同一底座或兼容 hookpoint）。在配置里需要设置：

- `raglens.llm_name`
- `raglens.sae_name`
- `raglens.hookpoint`

如果你希望“奖励打分模型”与“训练策略模型”一致，可以把 `raglens.llm_name` 指向同一个 checkpoint（代价是更重）。


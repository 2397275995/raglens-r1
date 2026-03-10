from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Literal, Dict, Any

import numpy as np
import torch

from verl import DataProto
from verl.utils.reward_score import qa_em

from .raglens_detector import RAGLensDetector


def _select_rm_score_fn(data_source: str):
    if data_source in [
        "nq",
        "triviaqa",
        "popqa",
        "hotpotqa",
        "2wikimultihopqa",
        "musique",
        "bamboogle",
        "hotpotqa_train_filter",
        "hotpotqa_train_filter_mq",
    ]:
        return qa_em.compute_score_em
    raise NotImplementedError(f"Unsupported data_source: {data_source}")


@dataclass
class RAGLensRewardConfig:
    enable: bool = False
    lambda_hall: float = 0.5
    combine_mode: Literal["add", "mul"] = "add"
    # safety clamp for combined reward (avoid destabilizing PPO)
    reward_min: float = -1.0
    reward_max: float = 2.0


class RewardManagerWithRAGLens:
    """
    在 RAG-R1 的原始 outcome reward（EM）基础上，叠加 RAGLens 幻觉分数项。

    关键点：
    - h = RAGLens.predict_proba(prompt, response) ∈ [0,1]，越大越“更可能幻觉”
    - r = r_base + λ(1-h)  或  r = r_base*(1-h)
    """

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        format_score: float = 0.0,
        raglens_cfg: Optional[RAGLensRewardConfig] = None,
        detector: Optional[RAGLensDetector] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.format_score = format_score

        self.raglens_cfg = raglens_cfg or RAGLensRewardConfig(enable=False)
        self.detector = detector
        if self.raglens_cfg.enable and self.detector is None:
            raise ValueError("raglens_cfg.enable=True 时必须传入 detector（RAGLensDetector）。")

    def _combine(self, r_base: float, h: float) -> float:
        # h: hallucination probability in [0,1]; reward prefers (1-h)
        if self.raglens_cfg.combine_mode == "add":
            r = float(r_base) + float(self.raglens_cfg.lambda_hall) * (1.0 - float(h))
        elif self.raglens_cfg.combine_mode == "mul":
            r = float(r_base) * (1.0 - float(h))
        else:
            raise ValueError(f"Unknown combine_mode: {self.raglens_cfg.combine_mode}")
        return float(np.clip(r, self.raglens_cfg.reward_min, self.raglens_cfg.reward_max))

    def __call__(self, data: DataProto):
        # 保持与原 RewardManager 行为一致：若已有 rm_scores 则直接返回
        if "rm_scores" in data.batch.keys():
            return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        already_print_data_sources: Dict[str, int] = {}

        for i in range(len(data)):
            data_item = data[i]

            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)
            sequences_str = prompt_str + response_str

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch["data_source"]
            compute_score_fn = _select_rm_score_fn(data_source)

            r_base = float(
                compute_score_fn(
                    solution_str=sequences_str,
                    ground_truth=ground_truth,
                    format_score=self.format_score,
                )
            )

            if self.raglens_cfg.enable:
                # RAGLens 以 (inputs, outputs) 为接口：输入=prompt，输出=response
                h = float(self.detector.predict_proba(prompt_str, response_str)[0])
                score = self._combine(r_base=r_base, h=h)
            else:
                score = r_base

            reward_tensor[i, valid_response_length - 1] = score

            already_print_data_sources.setdefault(data_source, 0)
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                if self.raglens_cfg.enable:
                    print(f"[reward] base={r_base:.4f} hall(h)={h:.4f} final={score:.4f}")
                print(sequences_str)

        return reward_tensor


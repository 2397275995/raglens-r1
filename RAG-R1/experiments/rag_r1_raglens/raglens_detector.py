import os
import sys
import pickle
from dataclasses import dataclass
from typing import Optional, Sequence, Union, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _repo_root_from_this_file() -> str:
    # .../rag-r1/RAG-R1/experiments/rag_r1_raglens/raglens_detector.py -> .../rag-r1/RAG-R1
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _workspace_root_from_repo_root(repo_root: str) -> str:
    # .../幻觉/rag-r1/RAG-R1 -> .../幻觉
    return os.path.abspath(os.path.join(repo_root, "..", ".."))


@dataclass
class RAGLensConfig:
    llm_name: str
    sae_name: str
    hookpoint: str
    cache_dir: Optional[str] = None
    device: Optional[str] = None  # e.g. "cuda", "cpu"
    torch_dtype: str = "bfloat16"  # "float16" | "bfloat16" | "float32"


class RAGLensDetector:
    """
    一个“可持久化”的 RAGLens 幻觉探测器封装：
    - 底层使用 RAGLens 的 SAE encoding + EBM (ExplainableBoostingClassifier)
    - 额外提供 save/load，便于在 PPO 训练时直接加载，不必每次重新 fit
    """

    def __init__(self, cfg: RAGLensConfig, top_k: int = 1000):
        self.cfg = cfg
        self.top_k = top_k

        self._tokenizer = None
        self._model = None
        self._sae = None
        self._raglens = None

        self.top_k_indices: Optional[np.ndarray] = None
        self.clf = None

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        return self._model

    @property
    def sae(self):
        return self._sae

    def _ensure_loaded(self):
        if self._raglens is not None:
            return

        repo_root = _repo_root_from_this_file()
        workspace_root = _workspace_root_from_repo_root(repo_root)

        # 让我们能 import RAGLens/src 下的模块（不要求 pip install）
        raglens_src = os.path.join(workspace_root, "RAGLens", "src")
        if raglens_src not in sys.path:
            sys.path.append(raglens_src)

        from sparsify import Sae  # RAGLens 依赖（requirements 里有）
        from RAGLens import RAGLens  # noqa: E402

        cache_dir = self.cfg.cache_dir
        if cache_dir is None:
            cache_dir = os.path.join(workspace_root, "huggingface", "hub")

        device = self.cfg.device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.cfg.torch_dtype, torch.bfloat16)

        tokenizer = AutoTokenizer.from_pretrained(self.cfg.llm_name, cache_dir=cache_dir)
        model = AutoModelForCausalLM.from_pretrained(
            self.cfg.llm_name,
            torch_dtype=torch_dtype if device != "cpu" else None,
            cache_dir=cache_dir,
            device_map="auto" if device != "cpu" else None,
        )
        model.eval()

        sae = Sae.load_from_hub(self.cfg.sae_name, hookpoint=self.cfg.hookpoint, device=device)
        sae.cfg.transcode = True if "transcoder" in self.cfg.sae_name else False
        sae.eval()

        raglens = RAGLens(tokenizer=tokenizer, model=model, sae=sae, hookpoint=self.cfg.hookpoint, top_k=self.top_k)

        # 如果我们 load 过 checkpoint，就把参数灌回去
        if self.top_k_indices is not None:
            raglens.top_k_indices = self.top_k_indices
        if self.clf is not None:
            raglens.clf = self.clf

        self._tokenizer = tokenizer
        self._model = model
        self._sae = sae
        self._raglens = raglens

    def fit(self, inputs: List[str], outputs: List[str], labels: List[int], **kwargs):
        self._ensure_loaded()
        self._raglens.fit(inputs=inputs, outputs=outputs, labels=labels, **kwargs)
        self.top_k_indices = np.array(self._raglens.top_k_indices)
        self.clf = self._raglens.clf

    def predict_proba(self, inputs: Union[str, Sequence[str]], outputs: Union[str, Sequence[str]]) -> np.ndarray:
        self._ensure_loaded()
        if self._raglens.top_k_indices is None:
            # 允许 load checkpoint 后直接用；若未设置则说明没 fit / 没 load
            raise RuntimeError("RAGLensDetector 未初始化 top_k_indices：请先 fit() 或 load() checkpoint。")
        probs = self._raglens.predict_proba(inputs=inputs, outputs=outputs)
        return np.asarray(probs, dtype=np.float32)

    def save(self, path: str):
        if self.top_k_indices is None or self.clf is None:
            raise RuntimeError("RAGLensDetector.save() 需要先 fit() 或 load() 使 top_k_indices/clf 可用。")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "cfg": self.cfg,
            "top_k": self.top_k,
            "top_k_indices": self.top_k_indices,
            "clf": self.clf,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "RAGLensDetector":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        det = cls(cfg=payload["cfg"], top_k=payload["top_k"])
        det.top_k_indices = payload["top_k_indices"]
        det.clf = payload["clf"]
        return det


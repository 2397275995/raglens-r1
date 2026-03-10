import argparse
import json
from typing import List, Dict, Any

from experiments.rag_r1_raglens.raglens_detector import RAGLensConfig, RAGLensDetector


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def main():
    parser = argparse.ArgumentParser(description="Fit RAGLens detector and export checkpoint for PPO reward.")
    parser.add_argument("--train_jsonl", type=str, required=True, help="jsonl with fields: input, output, label(0/1)")
    parser.add_argument("--out_ckpt", type=str, required=True, help="output .pkl path")

    parser.add_argument("--llm_name", type=str, required=True)
    parser.add_argument("--sae_name", type=str, required=True)
    parser.add_argument("--hookpoint", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=1000)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    items = _read_jsonl(args.train_jsonl)
    inputs = [it["input"] for it in items]
    outputs = [it["output"] for it in items]
    labels = [int(it["label"]) for it in items]

    cfg = RAGLensConfig(
        llm_name=args.llm_name,
        sae_name=args.sae_name,
        hookpoint=args.hookpoint,
        cache_dir=args.cache_dir,
        device=args.device,
        torch_dtype=args.torch_dtype,
    )
    det = RAGLensDetector(cfg=cfg, top_k=args.top_k)
    det.fit(inputs=inputs, outputs=outputs, labels=labels)
    det.save(args.out_ckpt)
    print(f"[ok] saved detector checkpoint to: {args.out_ckpt}")


if __name__ == "__main__":
    main()


# 这是一个“新实验入口”：不改动原版 `verl/trainer/main_ppo.py`，
# 只是在 reward_fn 注入 RAGLens 幻觉项。

import os

import ray
import hydra

from verl.trainer.ppo.ray_trainer import RayPPOTrainer

from experiments.rag_r1_raglens.raglens_detector import RAGLensDetector
from experiments.rag_r1_raglens.reward_manager_raglens import (
    RewardManagerWithRAGLens,
    RAGLensRewardConfig,
)

def _cfg_get(node, key: str, default=None):
    if node is None:
        return default
    # OmegaConf DictConfig supports .get(); fallback to getattr for safety
    try:
        return node.get(key, default)
    except Exception:
        return getattr(node, key, default)


@hydra.main(config_path="config", config_name="ppo_trainer_raglens", version_base=None)
def main(config):
    if not ray.is_initialized():
        ray.init(runtime_env={"env_vars": {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}})
    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from pprint import pprint
    from omegaconf import OmegaConf

    from verl.utils.fs import copy_local_path_from_hdfs
    from verl.utils import hf_tokenizer
    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    # print initial config
    pprint(OmegaConf.to_container(config, resolve=True))
    OmegaConf.resolve(config)

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer (for RL env / decoding)
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == "fsdp":
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup

        ray_worker_group_cls = RayWorkerGroup
    elif config.actor_rollout_ref.actor.strategy == "megatron":
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup

        ray_worker_group_cls = NVMegatronRayWorkerGroup
    else:
        raise NotImplementedError

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    if config.reward_model.enable:
        if config.reward_model.strategy == "fsdp":
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == "megatron":
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # ---------- RAGLens detector (optional) ----------
    raglens_reward_node = getattr(config, "raglens_reward", None)
    raglens_reward_cfg = RAGLensRewardConfig(
        enable=bool(_cfg_get(raglens_reward_node, "enable", False)),
        lambda_hall=float(_cfg_get(raglens_reward_node, "lambda_hall", 0.5)),
        combine_mode=str(_cfg_get(raglens_reward_node, "combine_mode", "add")),
        reward_min=float(_cfg_get(raglens_reward_node, "reward_min", -1.0)),
        reward_max=float(_cfg_get(raglens_reward_node, "reward_max", 2.0)),
    )

    detector = None
    if raglens_reward_cfg.enable:
        ckpt = _cfg_get(raglens_reward_node, "detector_ckpt", None)
        if ckpt is None:
            raise ValueError("raglens_reward.enable=True 但未设置 raglens_reward.detector_ckpt")

        ckpt = os.path.expanduser(str(ckpt))
        detector = RAGLensDetector.load(ckpt)

        # 允许用 yaml 覆盖 detector 里保存的 cfg（常见：换 cache_dir / device）
        rcfg = getattr(config, "raglens", None)
        if rcfg is not None:
            detector.cfg.cache_dir = _cfg_get(rcfg, "cache_dir", detector.cfg.cache_dir)
            detector.cfg.device = _cfg_get(rcfg, "device", detector.cfg.device)
            detector.cfg.torch_dtype = _cfg_get(rcfg, "torch_dtype", detector.cfg.torch_dtype)

    reward_fn = RewardManagerWithRAGLens(
        tokenizer=tokenizer,
        num_examine=0,
        raglens_cfg=raglens_reward_cfg,
        detector=detector,
    )

    val_reward_fn = RewardManagerWithRAGLens(
        tokenizer=tokenizer,
        num_examine=1,
        raglens_cfg=raglens_reward_cfg,
        detector=detector,
    )

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
    )
    trainer.init_workers()
    trainer.fit()


if __name__ == "__main__":
    main()


# configs/default.py

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Tuple


@dataclass
class ModelConfig:
    # --------------------------------------------------
    # Input / Image
    # --------------------------------------------------
    image_size: int = 256
    template_size: int = 128
    search_size: int = 256
    in_chans: int = 3

    # --------------------------------------------------
    # Patch Embedding
    # --------------------------------------------------
    patch_size: int = 16
    embed_dim: int = 256

    # --------------------------------------------------
    # Backbone / SASM
    # --------------------------------------------------
    num_heads: int = 8
    num_sasm_blocks: int = 6
    hidden_dim: int = 256
    mlp_ratio: float = 4.0
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1

    # --------------------------------------------------
    # Optional Modules
    # --------------------------------------------------
    use_tgsn: bool = True
    use_sa_assm: bool = True
    use_air: bool = True

    # --------------------------------------------------
    # TGSN
    # --------------------------------------------------
    tgsn_topk: int = 8
    tgsn_temp: float = 1.0

    # --------------------------------------------------
    # SA-ASSM
    # --------------------------------------------------
    sa_assm_state_dim: int = 256
    sa_assm_num_tokens: int = 16
    sa_assm_expand_ratio: float = 2.0

    # --------------------------------------------------
    # AIR
    # --------------------------------------------------
    air_hidden_dim: int = 128
    air_dropout: float = 0.0

    # --------------------------------------------------
    # Box Head
    # --------------------------------------------------
    bbox_head_dim: int = 256
    bbox_head_layers: int = 3

    # --------------------------------------------------
    # Multi-template
    # --------------------------------------------------
    template_fusion: str = "mean"   # mean | first | last

    # --------------------------------------------------
    # Misc
    # --------------------------------------------------
    norm_layer: str = "layernorm"
    act_layer: str = "gelu"
    use_abs_pos_emb: bool = False
    use_cls_token: bool = False


@dataclass
class TrainConfig:
    # --------------------------------------------------
    # Optimization
    # --------------------------------------------------
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 100

    # --------------------------------------------------
    # Scheduler
    # --------------------------------------------------
    scheduler: str = "cosine"
    min_lr: float = 1e-6
    warmup_epochs: int = 5

    # --------------------------------------------------
    # Training Details
    # --------------------------------------------------
    num_workers: int = 4
    pin_memory: bool = True
    amp: bool = True
    clip_grad: float = 1.0
    seed: int = 42
    prefetch_factor: int = 2

    # --------------------------------------------------
    # Temporal training
    # --------------------------------------------------
    temporal_unroll: int = 3
    state_detach_interval: int = 3

    # --------------------------------------------------
    # Sequence loss weighting
    # --------------------------------------------------
    temporal_loss_type: str = "weighted"  # mean | weighted
    temporal_loss_weights: Tuple[float, ...] = (0.2, 0.3, 0.5)

    # --------------------------------------------------
    # Template update training
    # 초반 수렴 안정화를 위해 update 강도를 완화
    # --------------------------------------------------
    use_template_update_training: bool = True
    train_template_update_interval: int = 2
    teacher_force_template: bool = True
    teacher_force_prob: float = 0.5
    keep_initial_template: bool = True

    # --------------------------------------------------
    # Loss weights
    # --------------------------------------------------
    cls_loss_weight: float = 1.0
    l1_loss_weight: float = 5.0
    giou_loss_weight: float = 2.0

    # --------------------------------------------------
    # Logging / Save
    # --------------------------------------------------
    print_freq: int = 20
    save_freq: int = 1
    output_dir: str = "./checkpoints"
    exp_name: str = "smtrack_sair"


@dataclass
class DataConfig:
    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------
    dataset_name: str = "GOT10K"
    data_root: str = "E:/SMTrack_v2/data/GOT10K"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"

    # --------------------------------------------------
    # Image Normalization
    # --------------------------------------------------
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # --------------------------------------------------
    # Sequence sampling
    # --------------------------------------------------
    num_templates: int = 4
    sequence_length: int = 3
    return_sequence: bool = True

    # --------------------------------------------------
    # Frame sampling
    # --------------------------------------------------
    max_frame_gap: int = 50
    min_frame_gap: int = 1
    samples_per_epoch: int = 20000

    # --------------------------------------------------
    # Crop factors
    # --------------------------------------------------
    template_factor: float = 2.0
    search_factor: float = 4.0

    # --------------------------------------------------
    # Drift-aware search noise
    # 초반 학습 안정화를 위해 noise 강도 완화
    # --------------------------------------------------
    enable_search_noise: bool = True
    search_noise_prob: float = 0.3
    center_jitter_factor: float = 0.15
    scale_jitter_factor: float = 0.08
    aspect_jitter_factor: float = 0.05
    box_perturb_factor: float = 0.05
    min_box_size: float = 2.0

    # --------------------------------------------------
    # Legacy fields (kept for compatibility)
    # --------------------------------------------------
    num_template: int = 4
    center_jitter: float = 2.0
    scale_jitter: float = 0.25

    # --------------------------------------------------
    # GOT-10K specific label handling
    # --------------------------------------------------
    use_absence_filter: bool = True
    exclude_cut_by_image: bool = False
    min_cover_value: float = 0.0

    # --------------------------------------------------
    # Augmentation
    # --------------------------------------------------
    horizontal_flip_prob: float = 0.5
    color_jitter_prob: float = 0.8
    grayscale_prob: float = 0.2


@dataclass
class TestConfig:
    # --------------------------------------------------
    # Inference
    # --------------------------------------------------
    template_update_interval: int = 20
    score_threshold: float = 0.5
    save_results: bool = True
    visualize: bool = False
    save_dir: str = "./results"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    test: TestConfig = field(default_factory=TestConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": asdict(self.model),
            "train": asdict(self.train),
            "data": asdict(self.data),
            "test": asdict(self.test),
        }


def get_config() -> Config:
    cfg = Config()

    # legacy compatibility
    if not hasattr(cfg.data, "num_templates"):
        cfg.data.num_templates = cfg.data.num_template

    return cfg


def get_config_dict() -> Dict[str, Any]:
    return get_config().to_dict()


if __name__ == "__main__":
    cfg = get_config()
    print(cfg)
    print(cfg.to_dict())
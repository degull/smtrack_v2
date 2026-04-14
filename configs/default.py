""" from dataclasses import dataclass, asdict, field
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

    # Residual / stabilization branch
    use_residual_box_head: bool = True
    residual_box_hidden_dim: int = 128
    residual_box_use_prev_box: bool = True
    residual_box_use_prev_state: bool = True
    residual_box_delta_scale: float = 1.0

    # --------------------------------------------------
    # Reliability / State correction
    # --------------------------------------------------
    use_state_reliability: bool = True
    reliability_hidden_dim: int = 128
    reliability_use_sigmoid: bool = True
    use_state_correction: bool = True
    state_correction_hidden_dim: int = 128
    state_correction_scale: float = 0.1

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
    epochs: int = 300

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
    sanity_check_only: bool = False

    # --------------------------------------------------
    # Temporal training
    # --------------------------------------------------
    temporal_unroll: int = 5
    state_detach_interval: int = 5

    # --------------------------------------------------
    # Sequence loss weighting
    # --------------------------------------------------
    temporal_loss_type: str = "weighted"  # mean | weighted
    temporal_loss_weights: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)

    # --------------------------------------------------
    # Template update training
    # --------------------------------------------------
    use_template_update_training: bool = True
    train_template_update_interval: int = 3
    teacher_force_template: bool = True
    teacher_force_prob: float = 0.3
    keep_initial_template: bool = True

    # Teacher forcing schedule
    use_teacher_force_schedule: bool = True
    teacher_force_prob_start: float = 0.5
    teacher_force_prob_mid: float = 0.3
    teacher_force_prob_end: float = 0.1
    teacher_force_mid_epoch: int = 40
    teacher_force_end_epoch: int = 80

    # --------------------------------------------------
    # Online / autoregressive training options
    # --------------------------------------------------
    use_autoregressive_rollout: bool = True
    rollout_use_pred_box_prob: float = 0.7
    rollout_grad_through_time: bool = True

    # --------------------------------------------------
    # Loss weights
    # --------------------------------------------------
    cls_loss_weight: float = 1.0
    l1_loss_weight: float = 5.0
    giou_loss_weight: float = 2.0
    final_box_aux_weight: float = 0.5

    # --------------------------------------------------
    # Temporal regularization
    # --------------------------------------------------
    use_temporal_loss: bool = True
    temporal_loss_weight: float = 0.3
    temporal_center_weight: float = 1.0
    temporal_size_weight: float = 0.25
    temporal_smooth_only_positive: bool = False

    # --------------------------------------------------
    # Reliability / correction loss
    # --------------------------------------------------
    use_reliability_loss: bool = False
    reliability_loss_weight: float = 0.05
    use_correction_reg_loss: bool = False
    correction_reg_loss_weight: float = 0.01

    # --------------------------------------------------
    # Logging / Save
    # --------------------------------------------------
    print_freq: int = 20
    save_freq: int = 1
    output_dir: str = "./checkpoints"
    exp_name: str = "smtrack_sair"

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------
    val_freq: int = 1
    use_online_validation: bool = True
    online_val_freq: int = 1
    online_val_max_sequences: int = 50
    online_val_visualize: bool = False
    online_val_save_dir: str = "./checkpoints/online_val"

    # Drift metric
    drift_iou_threshold: float = 0.2
    drift_patience: int = 3

    # --------------------------------------------------
    # State stability
    # --------------------------------------------------
    use_state_stability: bool = True
    state_clip_value: float = 10.0
    state_norm_clip_value: float = 200.0
    state_reset_threshold: float = 1000.0
    state_stability_eps: float = 1e-6
    skip_nonfinite_outputs: bool = True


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
    sequence_length: int = 7
    return_sequence: bool = True
    train_sequence_length: int = 5
    val_sequence_length: int = 5
    online_val_sequence_length: int = 7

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
    # --------------------------------------------------
    enable_search_noise: bool = True
    search_noise_prob: float = 0.5
    center_jitter_factor: float = 0.20
    scale_jitter_factor: float = 0.10
    aspect_jitter_factor: float = 0.08
    box_perturb_factor: float = 0.08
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
    # Large image guard / retry
    # --------------------------------------------------
    max_image_pixels: int = 80_000_000
    max_image_side: int = 8192
    max_retry: int = 20
    verbose_large_image_warning: bool = True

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
    template_update_interval: int = 5
    score_threshold: float = 0.5
    save_results: bool = True
    visualize: bool = False
    save_dir: str = "./results"

    # --------------------------------------------------
    # Search region control
    # --------------------------------------------------
    search_factor: float = 4.0
    min_search_factor: float = 3.6
    max_search_factor: float = 6.4

    # --------------------------------------------------
    # Stable online inference
    # --------------------------------------------------
    accept_score_threshold: float = 0.25
    emergency_score_threshold: float = 0.05
    template_update_score_threshold: float = 0.35

    reject_edge_sticky: bool = True
    reject_edge_score_threshold: float = 0.30

    max_center_shift_ratio: float = 2.5
    max_center_shift_pixels: float = 160.0

    # NOTE:
    # scale change는 reject 기준이 아니라 clamp 참고 기준
    max_scale_change: float = 2.2

    smooth_alpha: float = 0.65
    size_clamp_min_scale: float = 0.50
    size_clamp_max_scale: float = 2.00

    reject_recovery_search_gain: float = 1.15
    max_reject_streak_for_reset: int = 5

    use_confidence_weighted_update: bool = True
    confidence_low: float = 0.20
    confidence_high: float = 0.70
    alpha_low: float = 0.35
    alpha_high: float = 0.85

    # --------------------------------------------------
    # Online evaluation metrics
    # --------------------------------------------------
    compute_mean_iou: bool = True
    compute_drift_rate: bool = True
    drift_iou_threshold: float = 0.2
    drift_patience: int = 3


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

    # --------------------------------------------------
    # Legacy compatibility
    # --------------------------------------------------
    if not hasattr(cfg.data, "num_templates"):
        cfg.data.num_templates = cfg.data.num_template

    # temporal_unroll과 sequence_length 최소 정합성
    if cfg.train.temporal_unroll > cfg.data.train_sequence_length:
        cfg.train.temporal_unroll = cfg.data.train_sequence_length

    # temporal weights 길이 보정
    if len(cfg.train.temporal_loss_weights) != cfg.train.temporal_unroll:
        if cfg.train.temporal_unroll == 3:
            cfg.train.temporal_loss_weights = (0.2, 0.3, 0.5)
        elif cfg.train.temporal_unroll == 5:
            cfg.train.temporal_loss_weights = (0.10, 0.15, 0.20, 0.25, 0.30)
        elif cfg.train.temporal_unroll == 7:
            cfg.train.temporal_loss_weights = (0.06, 0.08, 0.10, 0.14, 0.18, 0.20, 0.24)
        else:
            uniform_w = 1.0 / float(cfg.train.temporal_unroll)
            cfg.train.temporal_loss_weights = tuple(
                [uniform_w for _ in range(cfg.train.temporal_unroll)]
            )

    return cfg


def get_config_dict() -> Dict[str, Any]:
    return get_config().to_dict()


if __name__ == "__main__":
    cfg = get_config()
    print(cfg)
    print(cfg.to_dict()) """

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

    # Residual / stabilization branch
    use_residual_box_head: bool = True
    residual_box_hidden_dim: int = 128
    residual_box_use_prev_box: bool = True
    residual_box_use_prev_state: bool = True
    residual_box_delta_scale: float = 1.0

    # --------------------------------------------------
    # Reliability / State correction
    # --------------------------------------------------
    use_state_reliability: bool = True
    reliability_hidden_dim: int = 128
    reliability_use_sigmoid: bool = True
    use_state_correction: bool = True
    state_correction_hidden_dim: int = 128
    state_correction_scale: float = 0.1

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
    batch_size: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 2

    # --------------------------------------------------
    # Scheduler
    # --------------------------------------------------
    scheduler: str = "cosine"
    min_lr: float = 1e-6
    warmup_epochs: int = 1

    # --------------------------------------------------
    # Training Details
    # --------------------------------------------------
    num_workers: int = 2
    pin_memory: bool = True
    amp: bool = True
    clip_grad: float = 1.0
    seed: int = 42
    prefetch_factor: int = 2
    sanity_check_only: bool = False

    # --------------------------------------------------
    # Temporal training
    # --------------------------------------------------
    temporal_unroll: int = 5
    state_detach_interval: int = 5

    # --------------------------------------------------
    # Sequence loss weighting
    # --------------------------------------------------
    temporal_loss_type: str = "weighted"  # mean | weighted
    temporal_loss_weights: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)

    # --------------------------------------------------
    # Template update training
    # --------------------------------------------------
    use_template_update_training: bool = True
    train_template_update_interval: int = 3
    teacher_force_template: bool = True
    teacher_force_prob: float = 0.3
    keep_initial_template: bool = True

    # Teacher forcing schedule
    use_teacher_force_schedule: bool = True
    teacher_force_prob_start: float = 0.5
    teacher_force_prob_mid: float = 0.3
    teacher_force_prob_end: float = 0.1
    teacher_force_mid_epoch: int = 40
    teacher_force_end_epoch: int = 80

    # --------------------------------------------------
    # Online / autoregressive training options
    # --------------------------------------------------
    use_autoregressive_rollout: bool = True
    rollout_use_pred_box_prob: float = 0.7
    rollout_grad_through_time: bool = True

    # --------------------------------------------------
    # Loss weights
    # --------------------------------------------------
    cls_loss_weight: float = 1.0
    l1_loss_weight: float = 5.0
    giou_loss_weight: float = 2.0
    final_box_aux_weight: float = 0.5

    # --------------------------------------------------
    # Temporal regularization
    # --------------------------------------------------
    use_temporal_loss: bool = True
    temporal_loss_weight: float = 0.3
    temporal_center_weight: float = 1.0
    temporal_size_weight: float = 0.25
    temporal_smooth_only_positive: bool = False

    # --------------------------------------------------
    # Reliability / correction loss
    # --------------------------------------------------
    use_reliability_loss: bool = False
    reliability_loss_weight: float = 0.05
    use_correction_reg_loss: bool = False
    correction_reg_loss_weight: float = 0.01

    # --------------------------------------------------
    # Logging / Save
    # --------------------------------------------------
    print_freq: int = 20
    save_freq: int = 1
    output_dir: str = "./checkpoints"
    exp_name: str = "smtrack_sair"

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------
    val_freq: int = 1
    use_online_validation: bool = True
    online_val_freq: int = 1
    online_val_max_sequences: int = 5
    online_val_visualize: bool = False
    online_val_save_dir: str = "./checkpoints/online_val"

    # Drift metric
    drift_iou_threshold: float = 0.2
    drift_patience: int = 3

    # --------------------------------------------------
    # State stability
    # --------------------------------------------------
    use_state_stability: bool = True
    state_clip_value: float = 10.0
    state_norm_clip_value: float = 200.0
    state_reset_threshold: float = 1000.0
    state_stability_eps: float = 1e-6
    skip_nonfinite_outputs: bool = True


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
    sequence_length: int = 7
    return_sequence: bool = True
    train_sequence_length: int = 5
    val_sequence_length: int = 5
    online_val_sequence_length: int = 5

    # --------------------------------------------------
    # Frame sampling
    # --------------------------------------------------
    max_frame_gap: int = 50
    min_frame_gap: int = 1
    samples_per_epoch: int = 400

    # --------------------------------------------------
    # Crop factors
    # --------------------------------------------------
    template_factor: float = 2.0
    search_factor: float = 4.0

    # --------------------------------------------------
    # Drift-aware search noise
    # --------------------------------------------------
    enable_search_noise: bool = True
    search_noise_prob: float = 0.5
    center_jitter_factor: float = 0.20
    scale_jitter_factor: float = 0.10
    aspect_jitter_factor: float = 0.08
    box_perturb_factor: float = 0.08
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
    # Large image guard / retry
    # --------------------------------------------------
    max_image_pixels: int = 80_000_000
    max_image_side: int = 8192
    max_retry: int = 20
    verbose_large_image_warning: bool = True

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
    template_update_interval: int = 5
    score_threshold: float = 0.5
    save_results: bool = True
    visualize: bool = False
    save_dir: str = "./results"

    # --------------------------------------------------
    # Search region control
    # --------------------------------------------------
    search_factor: float = 4.0
    min_search_factor: float = 3.6
    max_search_factor: float = 6.4

    # --------------------------------------------------
    # Stable online inference
    # --------------------------------------------------
    accept_score_threshold: float = 0.25
    emergency_score_threshold: float = 0.05
    template_update_score_threshold: float = 0.35

    reject_edge_sticky: bool = True
    reject_edge_score_threshold: float = 0.30

    max_center_shift_ratio: float = 2.5
    max_center_shift_pixels: float = 160.0

    # NOTE:
    # scale change는 reject 기준이 아니라 clamp 참고 기준
    max_scale_change: float = 2.2

    smooth_alpha: float = 0.65
    size_clamp_min_scale: float = 0.50
    size_clamp_max_scale: float = 2.00

    reject_recovery_search_gain: float = 1.15
    max_reject_streak_for_reset: int = 5

    use_confidence_weighted_update: bool = True
    confidence_low: float = 0.20
    confidence_high: float = 0.70
    alpha_low: float = 0.35
    alpha_high: float = 0.85

    # --------------------------------------------------
    # Online evaluation metrics
    # --------------------------------------------------
    compute_mean_iou: bool = True
    compute_drift_rate: bool = True
    drift_iou_threshold: float = 0.2
    drift_patience: int = 3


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

    # --------------------------------------------------
    # Legacy compatibility
    # --------------------------------------------------
    if not hasattr(cfg.data, "num_templates"):
        cfg.data.num_templates = cfg.data.num_template

    # temporal_unroll과 sequence_length 최소 정합성
    if cfg.train.temporal_unroll > cfg.data.train_sequence_length:
        cfg.train.temporal_unroll = cfg.data.train_sequence_length

    # temporal weights 길이 보정
    if len(cfg.train.temporal_loss_weights) != cfg.train.temporal_unroll:
        if cfg.train.temporal_unroll == 3:
            cfg.train.temporal_loss_weights = (0.2, 0.3, 0.5)
        elif cfg.train.temporal_unroll == 5:
            cfg.train.temporal_loss_weights = (0.10, 0.15, 0.20, 0.25, 0.30)
        elif cfg.train.temporal_unroll == 7:
            cfg.train.temporal_loss_weights = (0.06, 0.08, 0.10, 0.14, 0.18, 0.20, 0.24)
        else:
            uniform_w = 1.0 / float(cfg.train.temporal_unroll)
            cfg.train.temporal_loss_weights = tuple(
                [uniform_w for _ in range(cfg.train.temporal_unroll)]
            )

    return cfg


def get_config_dict() -> Dict[str, Any]:
    return get_config().to_dict()


if __name__ == "__main__":
    cfg = get_config()
    print(cfg)
    print(cfg.to_dict())
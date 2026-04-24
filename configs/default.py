from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Tuple, Optional


# =========================================================
# Model
# =========================================================

@dataclass
class ModelConfig:
    image_size: int = 256
    template_size: int = 128
    search_size: int = 256
    in_chans: int = 3

    patch_size: int = 16
    embed_dim: int = 256

    num_heads: int = 8
    num_sasm_blocks: int = 6
    hidden_dim: int = 256
    mlp_ratio: float = 4.0
    drop_rate: float = 0.0
    drop_path_rate: float = 0.1

    # --------------------------------------------------
    # Main ablations
    # --------------------------------------------------
    use_tgsn: bool = True
    use_sa_assm: bool = False
    use_air: bool = False

    # --------------------------------------------------
    # Recovery Head
    # --------------------------------------------------
    use_recovery_head: bool = True
    recovery_head_hidden_dim: int = 256
    recovery_head_num_layers: int = 2
    recovery_head_act: str = "gelu"
    recovery_head_dropout: float = 0.0

    # --------------------------------------------------
    # TGSN
    # --------------------------------------------------
    tgsn_topk: int = 8
    tgsn_temp: float = 1.0
    tgsn_hidden_dim: int = 256
    tgsn_attn_sharpen: float = 0.4
    tgsn_use_gate: bool = True

    # tracking-aware settings
    tgsn_box_format: str = "cxcywh"
    use_gt_template_prototype: bool = True

    # stabilized defaults
    tgsn_gamma_init: float = 0.05
    tgsn_gate_scale: float = 2.0
    tgsn_gate_power: float = 1.0
    tgsn_context_gain: float = 0.25
    tgsn_token_energy_suppress: bool = True
    tgsn_energy_min_denom: float = 1.0
    tgsn_center_bias: float = 1.0
    tgsn_score_center_bias: float = 0.0
    tgsn_template_center_bias: float = 0.3
    tgsn_score_scale_init: float = 8.0
    tgsn_bg_proto_weight: float = 0.35
    tgsn_sim_blend: float = 0.2
    tgsn_bg_blend: float = 0.7

    # --------------------------------------------------
    # TGSN anchor + weak backbone
    # --------------------------------------------------
    use_tgsn_anchor: bool = True
    tgsn_anchor_gain: float = 0.70
    backbone_mix_gain: float = 0.30
    input_residual_gain: float = 0.10
    use_gate_guided_anchor: bool = True
    anchor_gate_strength: float = 0.50
    use_anchor_norm_balancing: bool = True
    anchor_eps: float = 1e-6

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
    air_prior_floor: float = 0.10
    air_prior_ceiling: float = 0.90
    air_prior_smoothing: float = 0.85
    air_enhance_gain: float = 0.10
    air_suppress_gain: float = 0.04
    air_recovery_gain: float = 1.00
    air_balance_gain: float = 0.60
    air_keep_x_ratio: float = 0.20
    air_ffn_gain: float = 0.02

    # --------------------------------------------------
    # BBox Head
    # --------------------------------------------------
    bbox_head_dim: int = 256
    bbox_head_layers: int = 3

    use_residual_box_head: bool = True
    residual_box_hidden_dim: int = 128
    residual_box_use_prev_box: bool = True
    residual_box_use_prev_state: bool = True
    residual_box_delta_scale: float = 1.0

    use_state_reliability: bool = True
    reliability_hidden_dim: int = 128
    reliability_use_sigmoid: bool = True
    use_state_correction: bool = True
    state_correction_hidden_dim: int = 128
    state_correction_scale: float = 0.1

    template_fusion: str = "mean"
    norm_layer: str = "layernorm"
    act_layer: str = "gelu"
    use_abs_pos_emb: bool = False
    use_cls_token: bool = False

    # --------------------------------------------------
    # Backbone stability / target preservation
    # --------------------------------------------------
    backbone_target_prior_scale: float = 1.0
    backbone_target_prior_power: float = 1.10
    backbone_target_floor: float = 0.15
    backbone_background_floor: float = 0.10
    backbone_prior_fusion_alpha: float = 0.45
    backbone_prior_min: float = 0.10
    backbone_prior_max: float = 0.90
    backbone_prior_smoothing: float = 0.80

    backbone_tgsn_anchor_alpha: float = 0.65
    backbone_tgsn_anchor_threshold: float = 0.50
    backbone_tgsn_anchor_min_strength: float = 0.20

    backbone_state_gate_scale: float = 1.0
    backbone_residual_gate_scale: float = 1.0

    backbone_target_gain: float = 0.04
    backbone_background_suppress_gain: float = 0.01
    backbone_prototype_align_gain: float = 0.03
    backbone_prototype_align_residual: bool = True

    backbone_min_token_keep_ratio: float = 0.97
    backbone_state_residual_keep_ratio: float = 0.97

    backbone_state_update_gain: float = 0.01
    backbone_ffn_update_gain: float = 0.005

    backbone_state_apply_threshold: float = 0.60
    backbone_target_enhance_threshold: float = 0.50

    # output correction
    backbone_use_output_target_correction: bool = True
    backbone_output_target_gain: float = 0.35
    backbone_output_background_suppress_gain: float = 0.10
    backbone_output_anchor_gain: float = 0.30
    backbone_output_proto_align_gain: float = 0.30

    # structural preservation switches
    backbone_use_target_residual_anchor: bool = True
    backbone_target_residual_anchor_gain: float = 0.40

    backbone_use_prior_gated_state_update: bool = True
    backbone_prior_gated_state_min_scale: float = 0.25

    backbone_use_target_masked_ffn: bool = True
    backbone_target_masked_ffn_gain: float = 0.12

    # stronger backbone output stabilization
    backbone_output_input_mix_gain: float = 0.70
    backbone_output_proto_mix_gain: float = 0.80
    backbone_output_feat_mix_gain: float = 0.20
    backbone_output_hard_anchor_gain: float = 0.50
    backbone_output_bg_vector_suppress_gain: float = 0.10

    # --------------------------------------------------
    # Post-backbone refiner
    # --------------------------------------------------
    use_post_backbone_refiner: bool = False
    post_backbone_prior_fusion_alpha: float = 0.55
    post_backbone_target_gain: float = 0.35
    post_backbone_anchor_gain: float = 0.45
    post_backbone_proto_gain: float = 0.35
    post_backbone_background_suppress_gain: float = 0.12
    post_backbone_background_scale_gain: float = 0.08
    post_backbone_token_keep_ratio: float = 0.92


# =========================================================
# Loss
# =========================================================

@dataclass
class LossConfig:
    # main tracking loss weights used by losses/tracking_loss.py
    cls_weight: float = 1.0
    l1_weight: float = 5.0
    giou_weight: float = 2.0

    # TGSN supervision
    tgsn_gate_weight: float = 1.0
    tgsn_pos_weight: Optional[float] = 3.0
    cls_use_quality_target: bool = True


# =========================================================
# Train
# =========================================================

@dataclass
class TrainConfig:
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 100

    # TGSN warmup
    tgsn_warmup_epochs: int = 3

    scheduler: str = "cosine"
    min_lr: float = 1e-6
    warmup_epochs: int = 3

    num_workers: int = 4
    pin_memory: bool = True
    amp: bool = True
    clip_grad: float = 1.0
    seed: int = 42
    prefetch_factor: int = 2
    sanity_check_only: bool = False

    temporal_unroll: int = 5
    state_detach_interval: int = 7

    temporal_loss_type: str = "weighted"
    temporal_loss_weights: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.25, 0.30)

    # --------------------------------------------------
    # Template update training
    # --------------------------------------------------
    use_template_update_training: bool = True
    train_template_update_interval: int = 5
    train_template_update_score_threshold: float = 0.25
    train_template_update_min_accept_streak: int = 2
    template_update_warmup_epoch: int = 3

    teacher_force_template: bool = True
    teacher_force_prob: float = 0.2
    keep_initial_template: bool = True

    use_teacher_force_schedule: bool = True
    teacher_force_prob_start: float = 0.25
    teacher_force_prob_mid: float = 0.10
    teacher_force_prob_end: float = 0.02
    teacher_force_mid_epoch: int = 10
    teacher_force_end_epoch: int = 25

    use_autoregressive_rollout: bool = True
    rollout_use_pred_box_prob: float = 0.90
    rollout_grad_through_time: bool = True

    # --------------------------------------------------
    # Main losses (legacy / training log compatibility)
    # --------------------------------------------------
    cls_loss_weight: float = 1.0
    score_loss_weight: float = 2.0
    l1_loss_weight: float = 5.0
    giou_loss_weight: float = 2.0

    # --------------------------------------------------
    # Backbone supervision losses
    # --------------------------------------------------
    backbone_cls_loss_weight: float = 0.5
    backbone_score_loss_weight: float = 0.5
    use_backbone_score_reg_loss: bool = True

    # --------------------------------------------------
    # Temporal / regularization losses
    # --------------------------------------------------
    use_temporal_loss: bool = True
    temporal_loss_weight: float = 0.3
    temporal_center_weight: float = 1.0
    temporal_size_weight: float = 0.25
    temporal_smooth_only_positive: bool = False

    use_reliability_loss: bool = False
    reliability_loss_weight: float = 0.05
    use_correction_reg_loss: bool = False
    correction_reg_loss_weight: float = 0.01

    print_freq: int = 20
    save_freq: int = 1
    output_dir: str = "./checkpoints"
    exp_name: str = "smtrack_sair"

    val_freq: int = 1
    use_online_validation: bool = True
    online_val_freq: int = 1

    online_val_max_sequences: int = 10
    online_val_full_video: bool = True
    online_val_visualize: bool = False
    online_val_save_dir: str = "./checkpoints/online_val"

    mini_infer_max_frames: Optional[int] = None
    mini_infer_sequence_dir: Optional[str] = None
    mini_infer_visualize: bool = True
    mini_infer_batch_interval: int = 100

    save_module_probe: bool = True
    module_probe_interval: int = 200

    drift_iou_threshold: float = 0.2
    drift_patience: int = 3

    use_state_stability: bool = True
    state_clip_value: float = 10.0
    state_norm_clip_value: float = 200.0
    state_reset_threshold: float = 1000.0
    state_stability_eps: float = 1e-6
    skip_nonfinite_outputs: bool = True

    # --------------------------------------------------
    # Recovery losses
    # --------------------------------------------------
    recovery_cls_loss_weight: float = 1.0
    recovery_score_loss_weight: float = 1.0
    recovery_l1_loss_weight: float = 5.0
    recovery_giou_loss_weight: float = 2.0
    use_recovery_score_reg_loss: bool = True

    # --------------------------------------------------
    # Dataset target_score -> score supervision blend
    # --------------------------------------------------
    target_score_blend_weight: float = 0.40
    target_score_floor_scale: float = 0.40

    use_score_reg_loss: bool = True
    box_loss_type: str = "l1"
    smooth_l1_beta: float = 0.05
    clamp_boxes_to_unit: bool = True
    clamp_target_scores_min: float = 0.25
    clamp_recovery_target_scores_min: float = 0.25
    clamp_backbone_target_scores_min: float = 0.25
    min_box_size_norm: float = 1e-4

    train_gt_crop_warmup_epoch: int = 2
    train_crop_max_box_ratio: float = 0.60
    train_crop_max_area_ratio: float = 0.30
    train_crop_max_aspect_ratio: float = 6.0
    train_crop_center_out_margin_ratio: float = 0.25

    backbone_feature_align_loss_weight: float = 2.0
    backbone_feature_bg_margin: float = 0.0
    use_backbone_feature_align_loss: bool = True

    backbone_feature_sep_margin: float = 0.15
    backbone_feature_target_weight: float = 1.0
    backbone_feature_bg_weight: float = 1.0
    backbone_feature_sep_weight: float = 2.0


# =========================================================
# Data
# =========================================================

@dataclass
class DataConfig:
    dataset_name: str = "GOT10K"
    data_root: str = "E:/SMTrack_v2/data/GOT10K"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"

    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    num_templates: int = 4
    sequence_length: int = 5
    return_sequence: bool = True
    train_sequence_length: int = 5
    val_sequence_length: int = 5
    online_val_sequence_length: int = 10

    max_frame_gap: int = 50
    min_frame_gap: int = 1
    samples_per_epoch: int = 20000

    template_factor: float = 2.0
    search_factor: float = 4.0

    enable_search_noise: bool = True
    search_noise_prob: float = 0.5
    center_jitter_factor: float = 0.20
    scale_jitter_factor: float = 0.10
    aspect_jitter_factor: float = 0.08
    box_perturb_factor: float = 0.08
    min_box_size: float = 2.0

    use_absence_filter: bool = True
    exclude_cut_by_image: bool = False
    min_cover_value: float = 0.0

    max_image_pixels: int = 80_000_000
    max_image_side: int = 8192
    max_retry: int = 20
    verbose_large_image_warning: bool = True

    horizontal_flip_prob: float = 0.5
    color_jitter_prob: float = 0.8
    grayscale_prob: float = 0.2

    use_difficulty_sampling: bool = True
    difficulty_easy_prob: float = 0.60
    difficulty_medium_prob: float = 0.30
    difficulty_hard_prob: float = 0.10

    use_search_factor_jitter: bool = True
    search_factor_jitter_min: float = 0.90
    search_factor_jitter_max: float = 1.20

    use_random_template_sampling: bool = True

    target_score_min: float = 0.10
    target_score_max: float = 1.00
    target_score_difficulty_weight: float = 0.50


# =========================================================
# Test
# =========================================================

@dataclass
class TestConfig:
    template_update_interval: int = 8
    score_threshold: float = 0.5
    save_results: bool = True
    visualize: bool = False
    save_dir: str = "./results"

    search_factor: float = 4.0
    min_search_factor: float = 3.6
    max_search_factor: float = 6.4

    accept_score_threshold: float = 0.40
    emergency_score_threshold: float = 0.12
    template_update_score_threshold: float = 0.55

    reject_edge_sticky: bool = True
    reject_edge_score_threshold: float = 0.30

    max_center_shift_ratio: float = 1.6
    max_center_shift_pixels: float = 80.0
    max_scale_change: float = 1.6

    smooth_alpha: float = 0.45
    size_clamp_min_scale: float = 0.70
    size_clamp_max_scale: float = 1.40

    reject_recovery_search_gain: float = 1.25
    max_reject_streak_for_reset: int = 3

    use_confidence_weighted_update: bool = True
    confidence_low: float = 0.30
    confidence_high: float = 0.75
    alpha_low: float = 0.12
    alpha_high: float = 0.60

    compute_mean_iou: bool = True
    compute_drift_rate: bool = True
    drift_iou_threshold: float = 0.2
    drift_patience: int = 3

    hard_reject_motion_ratio: float = 1.15
    hard_reject_scale_ratio: float = 1.10
    suspicious_motion_ratio: float = 0.90
    suspicious_scale_ratio: float = 0.95
    reliable_update_threshold: float = 0.55

    recovery_trigger_streak: int = 2
    recovery_max_search_factor: float = 10.0
    recovery_accept_conf: float = 0.15
    recovery_alpha: float = 0.42
    recovery_motion_relax: float = 2.2
    recovery_scale_relax: float = 1.6
    recovery_soft_reset_streak: int = 4

    recovery_candidate_blend_alpha: float = 0.45
    recovery_max_center_shift_ratio: float = 1.45
    recovery_max_size_expand: float = 1.30

    recovery_force_accept_conf: float = 0.10
    recovery_force_alpha: float = 0.60
    recovery_streak_decay: int = 3
    recovery_anchor_mix_alpha: float = 0.55

    recovery_score_threshold: float = 0.25
    recovery_use_when_reject_streak: int = 2


# =========================================================
# Root config
# =========================================================

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    test: TestConfig = field(default_factory=TestConfig)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": asdict(self.model),
            "loss": asdict(self.loss),
            "train": asdict(self.train),
            "data": asdict(self.data),
            "test": asdict(self.test),
        }


# =========================================================
# Builders
# =========================================================

def get_config() -> Config:
    cfg = Config()

    if cfg.train.temporal_unroll > cfg.data.train_sequence_length:
        cfg.train.temporal_unroll = cfg.data.train_sequence_length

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
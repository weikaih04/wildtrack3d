"""SAM checkpoint resolution is preserved; raw shared depth survives the full bank."""
from wilddet3d.tracking.optional_depth_tracker import OptionalDepthBoxTracker


def configure_depth_training(model):
    """Chosen baseline: frozen RGB tracker, train depth residuals and new 3D head.

    Call after restoring weights and before building an optimizer. Forward math
    and gradient propagation through the frozen tracker remain differentiable.
    """
    from wilddet3d.tracking.depth_memory import DepthLinear
    model.requires_grad_(True)
    model.tracker.requires_grad_(False)
    for module in model.tracker.memory_attention.modules():
        if isinstance(module, DepthLinear):
            module.depth_proj.requires_grad_(True)
    return model


def build_optimizer(model, lr=1e-4, *, monitor_every=100,
                    monitor_path='outputs/optional_depth/depth_fusion.jsonl', logger=None):
    """Independent depth parameters have no weight decay; head parameters use .01."""
    import torch
    configure_depth_training(model)
    depth, head = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (depth if name.startswith('depth_fusion.') or '.depth_proj.' in name else head).append(parameter)
    groups = [dict(params=depth, weight_decay=0.)]
    if head:
        groups.append(dict(params=head, weight_decay=.01))
    optimizer = torch.optim.AdamW(groups, lr=lr)
    from wilddet3d.tracking.fusion_monitor import FusionMonitor
    optimizer.fusion_monitor = FusionMonitor(model, every=monitor_every,
        log_path=monitor_path, logger=logger).bind_optimizer(optimizer)
    return optimizer


def build_model(student_checkpoint, device="cpu", predict_3d=True, depth_dropout=0.5):
    from training.model.box_tracking.checkpoint import load_student
    student = load_student(student_checkpoint, device=device)
    # Load RGB weights strictly first, then extend only depth input columns.
    model = OptionalDepthBoxTracker(student, depth_dropout=depth_dropout,
                                    predict_3d=predict_3d).to(device)
    return configure_depth_training(model)

"""Shared decoder-stage 3D prediction for image and video (no learned adapters)."""
import torch


def predict_box3d_stages(head, hidden_states, ray_embeddings=None, depth_latents=None, *, layer_ids=None):
    """Preserve WildDet's per-layer conditioning and prediction functions."""
    if isinstance(hidden_states, (tuple, list)):
        hidden_states = torch.stack(hidden_states)
    regression, quality = head(hidden_states, ray_embeddings, depth_latents, layer_ids=layer_ids, return_stages=True)
    return [dict(regression3d=reg, quality3d_logits=conf)
            for reg, conf in zip(regression, quality)]

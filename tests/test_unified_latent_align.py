"""latent_align (UNIFIED_LATENT_ALIGN): LingBot latents of centre-padded images at their own pixels.

WildDet3D's LingbotDepthBackend runs LingBot on the unpadded image (its own token grid for that aspect) and pastes
that grid into the padded image's grid at the pad offset without resampling; install_aligned_repad resamples
instead. Latents here carry the pixel centre of their token, so misplacement is measured in pixels (CPU, no model).
"""
import pytest
import torch

from wilddet3d.depth.lingbot_backend import LingbotDepthBackend
from wilddet3d.unified.lingbot_lift import install_aligned_repad, resample_latents

HP = WP = 1008
CASES = {'16:9': (567, 1008), '4:3': (756, 1008), '3:4': (1008, 756), 'square': (1008, 1008)}


def backend():
    b = LingbotDepthBackend.__new__(LingbotDepthBackend)
    torch.nn.Module.__init__(b)
    b.num_tokens = 2400
    return b


def coordinate_latents(b, H, W, top, left):
    ho, wo = b._compute_token_grid(H, W)
    ys = (torch.arange(ho) + .5) * H / ho + top
    xs = (torch.arange(wo) + .5) * W / wo + left
    lat = torch.stack([xs[None].expand(ho, wo), ys[:, None].expand(ho, wo), torch.ones(ho, wo)])
    return lat.reshape(1, 3, -1).transpose(1, 2), (ho, wo)


def repad(b, H, W):
    top, left = (HP - H) // 2, (WP - W) // 2
    pad = [left, WP - W - left, top, HP - H - top]
    lat, (ho, wo) = coordinate_latents(b, H, W, top, left)
    hp, wp = b._compute_token_grid(HP, WP)
    if any(pad):
        b._crop_padding_single(torch.zeros(1, 3, HP, WP), torch.eye(3)[None], pad, HP, WP)
    out = b._repad_depth_latents(lat, ho, wo, hp, wp, top, left, HP, WP)
    out = out.transpose(1, 2).reshape(3, hp, wp)
    cy = (torch.arange(hp) + .5) * HP / hp
    cx = (torch.arange(wp) + .5) * WP / wp
    inside = (((cy >= top) & (cy <= top + H))[:, None] & ((cx >= left) & (cx <= left + W))[None])
    err = torch.stack([out[0] - cx[None], out[1] - cy[:, None]]).norm(dim=0)
    return out, inside, err, (ho, wo)


@pytest.mark.parametrize('case', ['16:9', '4:3', '3:4'])
def test_wilddet3d_repad_misplaces_latents(case):
    """Documents the bug: on non-square frames WildDet3D's paste is off by >= ~100 px (median)."""
    H, W = CASES[case]
    out, inside, err, _ = repad(backend(), H, W)
    filled = out[2] > 0
    assert float(err[filled].median()) > 90
    # the far right (landscape) / bottom (portrait) ~140-250 px of the content is never placed anywhere
    right, bottom = (WP - W) // 2 + W, (HP - H) // 2 + H
    assert float(out[0][filled].max()) < right - 100 or float(out[1][filled].max()) < bottom - 100


@pytest.mark.parametrize('case', list(CASES))
def test_aligned_repad_puts_every_latent_at_its_pixels(case):
    H, W = CASES[case]
    b = install_aligned_repad(backend())
    out, inside, err, (ho, wo) = repad(b, H, W)
    filled = out[2] > 0.5
    assert torch.equal(filled, inside) or bool((filled == inside).float().mean() > 0.97)
    # within half a content token (bilinear between token centres is exact for these linear coordinates;
    # border cells clamp to the outermost token centre)
    tol = 0.5 * max(H / ho, W / wo) + 1
    assert float(err[filled].max()) <= tol
    assert float(out[:, ~inside].abs().sum()) == 0


def test_aligned_repad_handles_unpadded_images_and_guards_order():
    b = install_aligned_repad(backend())
    lat = torch.randn(1, 49 * 49, 4)
    assert b._repad_depth_latents(lat, 49, 49, 49, 49, 0, 0, HP, WP) is lat      # no crop: square, unchanged
    with pytest.raises(RuntimeError, match='without a preceding crop'):
        b._repad_depth_latents(torch.randn(1, 37 * 65, 4), 37, 65, 49, 49, 220, 0, HP, WP)
    b._crop_padding_single(torch.zeros(1, 3, HP, WP), torch.eye(3)[None], [0, 0, 220, 221], HP, WP)
    with pytest.raises(RuntimeError, match='same image'):
        b._repad_depth_latents(torch.randn(1, 37 * 65, 4), 37, 65, 49, 49, 100, 0, HP, WP)


def test_resample_keeps_dtype_and_shape():
    lat = torch.randn(1, 37 * 65, 8, dtype=torch.bfloat16)
    out = resample_latents(lat, (37, 65), (567, 1008), (220, 0), (HP, WP), (49, 49))
    assert out.shape == (1, 49 * 49, 8) and out.dtype == torch.bfloat16


def test_lift_switch_installs_it():
    from test_unified_lingbot import FakeBackend
    from wilddet3d.unified.lingbot_lift import LingbotLift
    real = backend()
    LingbotLift(backend=real, latent_align=True)
    assert getattr(real, '_wt3d_aligned_repad', False)
    plain = backend()
    LingbotLift(backend=plain)
    assert not getattr(plain, '_wt3d_aligned_repad', False)
    from wilddet3d.unified.build import build_unified_s1
    with pytest.raises(ValueError, match='latent_align'):
        build_unified_s1(depth_backend='boxer', latent_align=True)


def test_checkpoint_records_the_placement():
    from wilddet3d.unified.lingbot_lift import LingbotLift
    on, off = LingbotLift(backend=backend(), latent_align=True), LingbotLift(backend=backend())
    assert int(on.state_dict()['latent_align_flag']) == 1 and int(off.state_dict()['latent_align_flag']) == 0


def test_config_default_is_aligned_for_lingbot(monkeypatch):
    import importlib
    monkeypatch.setenv('UNIFIED_DEPTH_BACKEND', 'lingbot')
    monkeypatch.delenv('UNIFIED_LATENT_ALIGN', raising=False)
    import configs.training.unified_s1 as cfg_mod
    cfg_mod = importlib.reload(cfg_mod)
    try:
        config = cfg_mod.get_config()
    except FileNotFoundError as error:                             # the config reads the training index
        pytest.skip(f'training data is not prepared: {error}')
    assert config.model.init_args.latent_align is True
    monkeypatch.setenv('UNIFIED_LATENT_ALIGN', '0')
    assert importlib.reload(cfg_mod).get_config().model.init_args.latent_align is False

"""Independent spatial/metric checks for the production depth-source adapter."""
import numpy as np
import pytest

from wilddet3d.data.native_depth_cache import pool_original_depth
from wilddet3d.data.native_preprocessing import centerpad_preprocessing
from wilddet3d.data.vggt_native_depth import register_vggt_depth


def expected_shape(hw):
    h, w = hw
    ch, cw = min(h, w*2), min(w, h*2)
    return [int(np.round(np.sqrt(1024*ch/cw)))*16,
            int(np.round(np.sqrt(1024*cw/ch)))*16]


def independent_registration(raw, hw, scale):
    h,w=hw;sh,sw=raw.shape
    ch,cw=min(h,w*2),min(w,h*2);top,left=(h-ch)//2,(w-cw)//2
    # Exact integer nearest-neighbor lookup, no adapter/torch geometry calls.
    yy=np.arange(ch,dtype=np.int64)*sh//ch
    xx=np.arange(cw,dtype=np.int64)*sw//cw
    metric=raw.astype(np.float32)*np.float32(scale)
    metric[~np.isfinite(raw)|(raw<=0)]=np.nan
    out=np.full(hw,np.nan,np.float32)
    out[top:top+ch,left:left+cw]=metric[yy[:,None],xx]
    return out


@pytest.mark.parametrize('hw',[[960,544],[544,960],[1280,720],[3840,2160],[300,1800],[1800,300]])
@pytest.mark.parametrize('dtype',[np.float16,np.float32])
def test_registration_matches_integer_reference_and_marks_crop_unknown(hw,dtype):
    shape=expected_shape(hw)
    raw=(np.arange(np.prod(shape)).reshape(shape)%97+1).astype(dtype)/dtype(8)
    raw[3,5]=np.nan;raw[8,4]=0;raw[9,7]=-1;raw[10,8]=np.inf
    actual,geometry=register_vggt_depth(raw,source_hw=hw,metric_scale=3.25,source_units='model_up_to_scale')
    reference=independent_registration(raw,hw,3.25)
    assert actual.dtype==np.float32
    np.testing.assert_array_equal(actual,reference)
    np.testing.assert_array_equal(np.isfinite(actual),np.isfinite(reference))
    assert geometry['source_hw']==hw


def test_pooling_keeps_crop_holes_and_padding_invalid_and_scales_once():
    hw=[300,1800];raw=np.full(expected_shape(hw),2,np.float16)
    registered,_=register_vggt_depth(raw,source_hw=hw,metric_scale=7,source_units='model_up_to_scale')
    patches,coverage=pool_original_depth(registered,hw)
    spec=centerpad_preprocessing(hw)
    rh,rw=spec['resized_hw'];left,_,top,_=spec['padding']
    # Independently apply nearest source->canvas then FP64 valid-only block means.
    yy=np.arange(rh,dtype=np.int64)*hw[0]//rh
    xx=np.arange(rw,dtype=np.int64)*hw[1]//rw
    canvas=np.full((1008,1008),np.nan,np.float32)
    canvas[top:top+rh,left:left+rw]=registered[yy[:,None],xx]
    blocks=canvas.reshape(72,14,72,14).transpose(0,2,1,3)
    counts=np.isfinite(blocks).sum((2,3))
    means=np.full((72,72),-1.,np.float64)
    np.divide(np.nansum(blocks,dtype=np.float64,axis=(2,3)),counts,out=means,where=counts>0)
    np.testing.assert_allclose(patches,means,rtol=4e-6,atol=1e-6)
    np.testing.assert_allclose(coverage,counts/196,atol=1e-7,rtol=0)
    np.testing.assert_allclose(patches[coverage>0],14.,rtol=0,atol=1e-6)
    assert (coverage==0).any() and (coverage>0).any()


@pytest.mark.parametrize('scale',[True,0,-1,float('nan'),float('inf'),1e40,1e-50,'1'])
def test_reject_invalid_scale(scale):
    with pytest.raises(ValueError):
        register_vggt_depth(np.ones((512,512),np.float16),source_hw=[512,512],metric_scale=scale,source_units='model_up_to_scale')


@pytest.mark.parametrize('units',['camera_z_meters','meters',None])
def test_reject_already_metric_or_unknown_units(units):
    with pytest.raises(ValueError,match='already metric'):
        register_vggt_depth(np.ones((512,512),np.float16),source_hw=[512,512],metric_scale=2,source_units=units)


def test_reject_saved_grid_and_dtype_mismatch():
    for raw in [np.ones((384,688),np.float16),np.ones((688,384),np.int16),np.ones((1,688,384),np.float16)]:
        with pytest.raises(ValueError):
            register_vggt_depth(raw,source_hw=[960,544],metric_scale=2,source_units='model_up_to_scale')


def test_reject_nonfinite_metric_conversion():
    with pytest.raises(ValueError,match='overflows'):
        register_vggt_depth(np.full((512,512),60000,np.float16),source_hw=[512,512],metric_scale=1e35,source_units='model_up_to_scale')

"""Render actual dataloader tensors and source RGB for depth/input debugging."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from wilddet3d.data.legacy.sav_video import SavVideoDataset
from wilddet3d.data.clip_ops import decode_video_frames
from tools.visualize_video_training import render_clip, depth_image, _write_mp4, as_numpy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True); p.add_argument('--rgb-root', required=True)
    p.add_argument('--cache-root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--limit', type=int, default=4); p.add_argument('--depth-max', type=float, default=10.)
    args = p.parse_args(); output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    captured = {}
    def capture(*a, **kw):
        decoded = decode_video_frames(*a, **kw); captured['decoded'] = decoded
        return decoded
    dataset = SavVideoDataset(args.manifest, args.rgb_root, args.cache_root, clip_length=8,
        max_objects=16, seed=20260915, random_start=False, depth_dropout=False,
        photometric=False, sampling_fps=2, decoder=capture)
    clips = []
    font = ImageFont.load_default(size=16)
    for index in range(min(args.limit, len(dataset))):
        sample = dataset[index]; x = sample['inputs']; vid = sample['meta']['video_id']
        folder = output/vid
        report = render_clip(sample, folder, panel_size=384, depth_max=args.depth_max)
        raw = captured['decoded'].images
        depth = as_numpy(x['depth_patches']); coverage = as_numpy(x['depth_coverage'])
        assert depth.dtype == np.float32 and depth.shape[-2:] == (72, 72)
        np.savez_compressed(folder/'training_tensors.npz', depth_m=depth, coverage=coverage,
            intrinsics=as_numpy(x['intrinsics']), source_frame_indices=as_numpy(x['source_frame_indices']),
            timestamps_s=as_numpy(x['timestamps_s']), boxes2d_xyxy_px=as_numpy(sample['targets']['boxes2d_xyxy_px']),
            boxes3d_camera=as_numpy(sample['targets']['boxes3d_cam']))
        frames, panels = [], []
        for t, rec in enumerate(report['frames']):
            rgb = Image.fromarray(np.rint((as_numpy(x['images'][t]).transpose(1,2,0)+1)*127.5).clip(0,255).astype(np.uint8))
            diagnostic = Image.open(folder/f'frame_{t:04d}.png')
            rgb2d = diagnostic.crop((0,32,384,416)); rgb3d = diagnostic.crop((384,32,768,416))
            heat, stats = depth_image(depth[t], coverage[t], depth_max=args.depth_max)
            cov = Image.fromarray(np.repeat(np.rint(coverage[t,0]*255).astype(np.uint8)[...,None],3,axis=-1))
            overlay = Image.blend(rgb.resize((384,384)), heat.resize((384,384), Image.Resampling.NEAREST), .45)
            pictures = [ImageOps.pad(raw[t], (384,384)), rgb2d, rgb3d,
                        heat.resize((384,384),Image.Resampling.NEAREST), overlay,
                        cov.resize((384,384),Image.Resampling.NEAREST)]
            titles = ['Source RGB (display resized)', 'Training RGB + manual 2D', 'Training RGB + pseudo 3D',
                      f'Input depth: 0-{args.depth_max:g} m; gray=missing', 'RGB + patch depth overlay', 'Depth coverage: black=0, white=1']
            canvas = Image.new('RGB',(1152,876),(20,22,28)); draw=ImageDraw.Draw(canvas)
            draw.text((8,8),f'{vid} | step {t} | source {rec["source_frame_index"]} | {rec["timestamp_s"]:.3f}s',font=font,fill='white')
            for j,(pic,title) in enumerate(zip(pictures,titles)):
                left=(j%3)*384; top=40+(j//3)*418
                draw.text((left+6,top),title,font=font,fill='white');canvas.paste(pic,(left,top+26))
            canvas.save(folder/f'debug_{t:02d}.webp',quality=88)
            for label,picture in [('source',raw[t]),('rgb',rgb),('box2d',rgb2d),('box3d',rgb3d)]:
                picture=picture.copy();picture.thumbnail((768,768));picture.save(folder/f'{label}_{t:02d}.webp',quality=88)
            panels.append(canvas)
            frames.append(dict(step=t, source_frame=rec['source_frame_index'],time_s=rec['timestamp_s'],
                depth_m=depth[t,0].tolist(),coverage=coverage[t,0].tolist(),stats=stats,
                camera_K=rec['intrinsics_input_pixels'],objects=rec['objects']))
        _write_mp4(folder/'debug.mp4',panels,as_numpy(x['timestamps_s']))
        clip = dict(video_id=vid, object_ids=report['object_ids'],frames=frames,
                    source=dataset.records[index],preprocessing=report['preprocessing'],
                    depth_max=args.depth_max,depth_dropout='disabled',photometric=False)
        (folder/'viewer.json').write_text(json.dumps(clip,allow_nan=False,separators=(',',':')))
        clips.append(dict(video_id=vid,object_ids=report['object_ids'],frames=len(frames),
                          depth_present_frames=sum(f['stats']['available'] for f in frames),
                          valid_patch_fraction=float((coverage>0).mean()),
                          median_depth_m=float(np.median(depth[coverage>0])) if (coverage>0).any() else None,
                          min_depth_m=float(depth[coverage>0].min()) if (coverage>0).any() else None,
                          max_depth_m=float(depth[coverage>0].max()) if (coverage>0).any() else None))
        print(json.dumps(clips[-1]),flush=True)
    (output/'summary.json').write_text(json.dumps(dict(manifest=args.manifest,manifest_sha256=dataset.manifest_sha256,
        code='827b3a2',frames_per_clip=8,sampling_fps=2,input_hw=[1008,1008],depth_hw=[72,72],
        depth_dtype='float32',depth_units='camera_z_meters',model_predictions=False,clips=clips),indent=2)+'\n')


if __name__=='__main__': main()

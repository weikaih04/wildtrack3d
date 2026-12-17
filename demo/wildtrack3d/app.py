"""WildTrack3D Gradio demo: prompt objects with 2D boxes on the first frame, track them in 3D through a video.

The model is a unified S2 checkpoint (SAM3.1 tracker + LingBot depth + 3D head); inference is the evaluation
path (``wilddet3d.unified.s2.UnifiedStream``: one encode + one causal step per frame, monocular depth only).
Run with the training environment (model switches come from the UNIFIED_* env, as in eval_s2_ckpt.py):

    bash demo/wildtrack3d/run_demo.sh CKPT [PORT]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
if os.environ.get('WT3D_DEMO_DEPS'):            # gradio/plotly installed apart: appended, the env's packages win
    sys.path.append(os.environ['WT3D_DEMO_DEPS'])

from wilddet3d.eval.track3d.visualize import draw_box3d, put_text, track_color  # noqa: E402
from wilddet3d.wt3d import boxes as box_ops  # noqa: E402
from wilddet3d.tracker import WildTrack3D, default_intrinsics, draw_tracks, write_video  # noqa: E402
from wilddet3d.tracker import read_video as _read_video  # noqa: E402

EXAMPLES = Path(os.environ.get('WT3D_DEMO_EXAMPLES') or os.path.join(os.environ.get('WT3D_WORKSPACE') or str(Path(__file__).resolve().parents[2]), 'outputs/wt3d_demo/examples'))
MODEL = None
PROVENANCE = {}


# ----------------------------------------------------------------------------------------------- model
def load_model(ckpt):
    """The inference API (wilddet3d/tracker.py), built exactly as scripts/unified/eval_s2_ckpt.py builds the model."""
    global MODEL, PROVENANCE
    MODEL = WildTrack3D.from_checkpoint(ckpt)
    PROVENANCE = MODEL.provenance
    print(f'[demo] model loaded: {PROVENANCE}', flush=True)


# ----------------------------------------------------------------------------------------------- video io
def read_video(path, target_fps, max_frames):
    """RGB uint8 frames sampled to ~target_fps (never above the source rate), and the output fps."""
    return _read_video(path, target_fps, max_frames, return_fps=True)


def first_frame(path):
    import av
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format='rgb24')
    raise ValueError('could not decode the first frame')


def default_K(h, w, hfov_deg):
    return default_intrinsics(h, w, hfov_deg)


# ----------------------------------------------------------------------------------------------- inference
def run_tracking(frames, K, boxes, progress=None):
    """Per-frame predictions of the prompted objects (boxes: original-pixel xyxy on frames[0])."""
    return MODEL.track(frames, boxes, K, progress)


# ----------------------------------------------------------------------------------------------- rendering
def render(frames, results, K, labels, show_masks=True, show_depth=False, threshold=0.5):
    return draw_tracks(frames, results, K, labels, show_masks=show_masks, show_depth=show_depth, threshold=threshold)


def bev_figure(results, labels, threshold=0.5):
    """Bird's-eye view (camera x right, z forward) of each object's centre per frame, camera-relative."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, label in enumerate(labels):
        pts = [(r['center'][i][0], r['center'][i][2]) for r in results
               if r['center'] is not None and r['score'][i] >= threshold and np.isfinite(r['center'][i]).all()]
        if not pts:
            continue
        x, z = np.asarray(pts).T
        c = 'rgb(%d,%d,%d)' % track_color(i + 1)
        fig.add_trace(go.Scatter(x=x, y=z, mode='lines+markers', name=f'{i + 1}:{label}',
                                 line=dict(color=c, width=2), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode='markers', name='camera', marker=dict(symbol='triangle-up', size=12,
                                                                                         color='black')))
    fig.update_layout(title="Object centres per frame (camera frame, top view)", xaxis_title='x (m, right)',
                      yaxis_title='z (m, forward)', yaxis=dict(scaleanchor='x'), height=450, margin=dict(l=40, r=10, t=40, b=40))
    return fig


def export_json(results, labels, fps, K, path):
    rows = []
    for t, r in enumerate(results):
        for i, label in enumerate(labels):
            row = dict(frame=t, time_s=round(t/fps, 3), object=i + 1, label=label, score=float(r['score'][i]))
            if r['center'] is not None:
                row.update(center_cam=r['center'][i].round(4).tolist(), dims_WHL=r['dims'][i].round(4).tolist(),
                           R_cam=r['R'][i].round(5).tolist())
            rows.append(row)
    Path(path).write_text(json.dumps(dict(model=PROVENANCE, K=np.asarray(K).tolist(), fps=fps,
                                          convention='OpenCV camera, metres; dims = W,H,L; R_cam = object->camera',
                                          predictions=rows)))


# ----------------------------------------------------------------------------------------------- UI helpers
def draw_prompts(image, boxes, labels):
    img = image.copy()
    t = max(2, int(round(max(img.shape[:2])/400)))
    for i, b in enumerate(boxes):
        c = track_color(i + 1)
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, t)
        put_text(img, f'{i + 1}:{labels[i] if i < len(labels) else "object"}', (b[0], b[1] - 4), c)
    return img


ZERO_SHOT = ('wild6d', 'dynopets', 'hot3d', 'argoverse2')    # never in this model's training splits


def list_examples():
    """Dropdown choices (label, name): zero-shot sets first, then in-the-wild SA-V, then the other held-out sets."""
    items = []
    for p in EXAMPLES.glob('*.json'):
        meta = json.loads(p.read_text())
        dataset = meta['dataset'].split('/')[0]
        group = 0 if dataset in ZERO_SHOT else 1 if dataset == 'sav' else 2
        tag = ['zero-shot', 'in-the-wild (SA-V held-out)', 'held-out'][group]
        names = ', '.join(dict.fromkeys(meta['labels']))
        items.append((group, dataset, p.stem, f'[{tag}] {dataset}: {names} ({meta["frames"]} frames)'))
    return [(label, name) for _, _, name, label in sorted(items)]


def build_ui():
    global gr
    import gradio as gr

    def load_example(name):
        meta = json.loads((EXAMPLES/f'{name}.json').read_text())
        video = str(EXAMPLES/f'{name}.mp4')
        frame = first_frame(video)
        K = np.asarray(meta['K'])
        st = dict(frame=frame, boxes=meta['boxes'], labels=meta['labels'], pending=None)
        info = f"{meta['dataset']} · {meta['video_id']} · {meta['frames']} frames @ {meta['fps']:.1f} FPS"
        return (video, draw_prompts(frame, st['boxes'], st['labels']), st, K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                ', '.join(meta['labels']), info)

    def new_video(video, hfov):
        if not video:
            return None, dict(frame=None, boxes=[], labels=[], pending=None), 0, 0, 0, 0, '', ''
        frame = first_frame(video)
        h, w = frame.shape[:2]
        K = default_K(h, w, hfov)
        return (frame, dict(frame=frame, boxes=[], labels=[], pending=None), K[0, 0], K[1, 1], K[0, 2], K[1, 2], '',
                f'{w}x{h}; intrinsics from horizontal FOV {hfov:.0f}°: edit fx/fy/cx/cy if you know them')

    def click(st, labels_text, evt: gr.SelectData):
        if st is None or st.get('frame') is None:
            return gr.update(), st
        x, y = evt.index
        if st.get('pending') is None:
            st['pending'] = (x, y)
            img = draw_prompts(st['frame'], st['boxes'], _labels(labels_text, len(st['boxes'])))
            cv2.circle(img, (int(x), int(y)), max(4, img.shape[1]//200), (255, 255, 255), -1)
            return img, st
        x0, y0 = st.pop('pending')
        st['pending'] = None
        box = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
        if box[2] - box[0] > 2 and box[3] - box[1] > 2:
            st['boxes'].append([float(v) for v in box])
        return draw_prompts(st['frame'], st['boxes'], _labels(labels_text, len(st['boxes']))), st

    def undo(st, labels_text):
        if st and st.get('boxes'):
            st['boxes'].pop()
        st['pending'] = None
        return (draw_prompts(st['frame'], st['boxes'], _labels(labels_text, len(st['boxes'])))
                if st.get('frame') is not None else None), st

    def clear(st):
        st['boxes'], st['pending'] = [], None
        return st.get('frame'), st

    def run(video, st, fx, fy, cx, cy, labels_text, fps, max_frames, show_masks, show_depth, progress=gr.Progress()):
        if not video:
            raise gr.Error('Pick an example or upload a video first.')
        if not st or not st.get('boxes'):
            raise gr.Error('Draw at least one box on the first frame (click two opposite corners).')
        started = time.time()
        frames, out_fps = read_video(video, fps, int(max_frames))
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        labels = _labels(labels_text, len(st['boxes']))
        results = run_tracking(frames, K, st['boxes'], progress)
        rendered = render(frames, results, K, labels, show_masks, show_depth)
        tmp = Path(tempfile.mkdtemp(prefix='wt3d_demo_'))
        write_video(tmp/'tracked.mp4', rendered, out_fps)
        export_json(results, labels, out_fps, K, tmp/'predictions.json')
        took = time.time() - started
        return (str(tmp/'tracked.mp4'), bev_figure(results, labels), str(tmp/'predictions.json'),
                f'{len(frames)} frames at {out_fps:.1f} FPS, {len(labels)} objects, {took:.1f} s '
                f'({len(frames)/max(took, 1e-6):.1f} frames/s)')

    with gr.Blocks(title='WildTrack3D demo') as demo:
        gr.Markdown(f"# WildTrack3D: promptable 3D object tracking in video\n"
                    f"Pick an example (held-out evaluation clips) or upload a video, draw 2D boxes on the **first "
                    f"frame** (click two opposite corners per box), then **Track**. Output: masks + 3D boxes "
                    f"(metric, camera frame) per frame. Monocular only (no depth input). "
                    f"Checkpoint: `{Path(PROVENANCE.get('checkpoint', '')).parent.parent.parent.name}` "
                    f"epoch {PROVENANCE.get('epoch')}.")
        st = gr.State(dict(frame=None, boxes=[], labels=[], pending=None))
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(list_examples(), label='Example clip (40 clips, none seen in training)', value=None)
                info = gr.Markdown()
                video = gr.Video(label='Input video', height=300)
                hfov = gr.Slider(30, 120, value=60, step=1, label='Default horizontal FOV for uploads (deg)')
                with gr.Row():
                    fx = gr.Number(label='fx'); fy = gr.Number(label='fy'); cx = gr.Number(label='cx'); cy = gr.Number(label='cy')
                labels_text = gr.Textbox(label='Object names (comma separated, display only)', placeholder='cup, laptop')
                with gr.Row():
                    fps = gr.Slider(1, 10, value=2, step=1, label='Processing FPS (trained at ~2)')
                    max_frames = gr.Slider(5, 200, value=60, step=1, label='Max frames')
                with gr.Row():
                    show_masks = gr.Checkbox(value=True, label='Show masks')
                    show_depth = gr.Checkbox(value=False, label='Show LingBot depth inset')
            with gr.Column(scale=1):
                prompt_img = gr.Image(label='First frame: click two corners per box', interactive=False, height=420)
                with gr.Row():
                    undo_btn = gr.Button('Undo box'); clear_btn = gr.Button('Clear boxes')
                    run_btn = gr.Button('Track', variant='primary')
                status = gr.Markdown('Pick an example, then click **Track**.')
                out_video = gr.Video(label='3D tracking result', height=420, autoplay=True)
        with gr.Row():
            bev = gr.Plot(label="Top view")
            out_json = gr.File(label='Predictions (JSON)')

        example.change(load_example, example, [video, prompt_img, st, fx, fy, cx, cy, labels_text, info])
        video.upload(new_video, [video, hfov], [prompt_img, st, fx, fy, cx, cy, labels_text, info])
        prompt_img.select(click, [st, labels_text], [prompt_img, st])
        undo_btn.click(undo, [st, labels_text], [prompt_img, st])
        clear_btn.click(clear, st, [prompt_img, st])
        run_btn.click(lambda: '**Tracking...** (about 5-20 s for 20-60 frames)', None, status, queue=False).then(
            run, [video, st, fx, fy, cx, cy, labels_text, fps, max_frames, show_masks, show_depth],
            [out_video, bev, out_json, status], scroll_to_output=True)
    return demo


def _labels(text, n):
    names = [s.strip() for s in (text or '').split(',') if s.strip()]
    return [names[i] if i < len(names) else 'object' for i in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('ckpt')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true', help='gradio.live public link')
    parser.add_argument('--selftest', help='first run one example end to end and write the result video here')
    parser.add_argument('--selftest-only', action='store_true', help='exit after --selftest')
    args = parser.parse_args()
    load_model(args.ckpt)
    if args.selftest:
        name = list_examples()[0][1] if not os.environ.get('SELFTEST_EXAMPLE') else os.environ['SELFTEST_EXAMPLE']
        meta = json.loads((EXAMPLES/f'{name}.json').read_text())
        frames, out_fps = read_video(EXAMPLES/f'{name}.mp4', 2, 30)
        t0 = time.time()
        results = run_tracking(frames, np.asarray(meta['K']), meta['boxes'])
        print(f'[selftest] {name}: {len(frames)} frames in {time.time() - t0:.1f}s', flush=True)
        Path(args.selftest).mkdir(parents=True, exist_ok=True)
        write_video(Path(args.selftest)/f'{name}.mp4', render(frames, results, np.asarray(meta['K']), meta['labels'],
                                                               show_depth=True), out_fps)
        for t in (0, len(results)//2, len(results) - 1):
            r = results[t]
            print(t, 'score', r['score'].round(2), 'z', None if r['center'] is None else r['center'][:, 2].round(2),
                  'dims', None if r['dims'] is None else r['dims'].round(2).tolist(), flush=True)
        if args.selftest_only:
            return
    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(server_name='0.0.0.0', server_port=args.port, share=args.share,
                                                   allowed_paths=[str(EXAMPLES), tempfile.gettempdir()])


if __name__ == '__main__':
    main()

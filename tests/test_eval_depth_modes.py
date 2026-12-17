"""Per-depth-mode Omni3D evaluation: each mode reads its own predictions, tasks spread over ranks."""
import torch

from configs.base.base_connector import CONN_OMNI3D_DET3D_EVAL
from vis4d.engine.connectors.util import get_inputs_for_pred_and_data
from wilddet3d.unified.eval_callback import DATASET_COST, Omni3DDepthModesCallback, mode_key_mapping, schedule


def test_mode_key_mapping_reads_mode_predictions():
    preds = {m: dict(boxes=[torch.full((1, 4), float(i))], scores=[torch.ones(1) * i],
                     class_ids=[torch.zeros(1, dtype=torch.long)], boxes3d=[torch.full((1, 10), float(i))])
             for i, m in enumerate(('rgb', 'depth'))}
    data = dict(sample_names=['a'], dataset_name=['KITTI_test'])
    for i, mode in enumerate(('rgb', 'depth')):
        got = get_inputs_for_pred_and_data(mode_key_mapping(CONN_OMNI3D_DET3D_EVAL, mode), preds, data)
        assert float(got['pred_boxes3d'][0][0, 0]) == i and got['dataset_names'] == ['KITTI_test']
    assert CONN_OMNI3D_DET3D_EVAL['pred_boxes']['key'] == 'boxes'   # original mapping untouched


def test_schedule_covers_every_task_and_splits_the_slowest():
    tasks = [(m, d) for m in ('rgb', 'depth') for d in DATASET_COST]
    owner = schedule(tasks, 8)
    assert set(owner) == set(tasks) and set(owner.values()) <= set(range(8))
    assert owner[('rgb', 'Hypersim_test')] != owner[('depth', 'Hypersim_test')]
    load = [sum(DATASET_COST[d] for (m, d), r in owner.items() if r == rank) for rank in range(8)]
    assert max(load) == DATASET_COST['Hypersim_test']
    assert set(schedule(tasks, 1).values()) == {0}


class FakeOmni3D:
    def __init__(self, value):
        self.value, self.dataset_names = value, ['A_test', 'B_test']
        self.evaluators, self.calls = {}, []
        self.metrics = ['3D']

    def reset(self):
        self.calls.append('reset')

    def evaluate_dataset(self, name, metric):
        return {'AP': self.value}, name, {}

    def aggregate(self, metric, per_dataset):
        assert list(per_dataset) == self.dataset_names
        return {'AP': sum(v[0]['AP'] for v in per_dataset.values())}, 'table'


def test_single_process_run_eval_logs_each_mode():
    cb = Omni3DDepthModesCallback(evaluators=dict(rgb=FakeOmni3D(1.0), depth=FakeOmni3D(2.0)),
                                  key_mapping=CONN_OMNI3D_DET3D_EVAL)
    assert cb.run_eval() == {'rgb/3D/AP': 2.0, 'depth/3D/AP': 4.0}
    assert cb.evaluators['rgb'].calls == ['reset']

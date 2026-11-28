"""Kaggle-only parent binding helpers. No trainer, release or runnable job.

The future full-fit caller must validate its KD release, all 15 base fits,
source/environment/cache locks and the trusted evidence before calling these.
"""
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Never import on laptop'
import random
import numpy as np
import torch
from parent_contract import check_parent, check_checkpoint_metadata, check_phase_bytes, check_student_initialization
from controlled_training_components import new_model
from controlled_fusion import make_model
from kaggle_controlled_trainer import match_file, state_hash

def validate_parent_inputs(parent_root, record, model, seed, phase_rows):
    check_parent(record, model, seed)
    root = Path(parent_root).resolve(); input_root = Path('/kaggle/input').resolve()
    assert root.is_relative_to(input_root)
    for name, expected in record['members'].items():
        path = (root/name).resolve(); assert path.is_relative_to(root)
        match_file(path, expected)
    check_phase_bytes((root/'PHASE_INDEX.json').read_bytes(), record, phase_rows)
    return root

def load_frozen_teacher(parent_root, record, seed, phase_rows):
    root = validate_parent_inputs(parent_root, record, 'efficientnet_v2_s', seed, phase_rows)
    checkpoint = torch.load(root/'best.pth', map_location='cpu', weights_only=True)
    check_checkpoint_metadata(checkpoint, record, seed)
    teacher = new_model('efficientnet_v2_s', seed)
    teacher.load_state_dict(checkpoint['model_state'], strict=True)
    assert all(bool(torch.isfinite(value).all()) for value in teacher.state_dict().values())
    teacher = teacher.cuda().eval(); teacher.requires_grad_(False)
    assert all(p.grad is None for p in teacher.parameters())
    del checkpoint
    return teacher, dict(job_id=record['receipt']['job']['job_id'],checkpoint=record['members']['best.pth'],
        state_sha256=state_hash(teacher.state_dict()),weights_only=True,frozen=True)

def new_matched_student(control, seed):
    # Call only AFTER teacher creation/loading: match the exact released init sequence.
    check_parent(control, 'adaptive_softmax', seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    student = new_model('adaptive_softmax', seed)
    initial = state_hash(student.state_dict())
    reference = make_model('adaptive_softmax', seed, num_classes=12)
    own = student.state_dict(); ref = reference.state_dict()
    shared = [k for k in own if k in ref and own[k].shape == ref[k].shape and not k.startswith(('gate_proj.','fused_head.'))]
    assert shared and all(torch.equal(own[k], ref[k]) for k in shared)
    common = state_hash({k:own[k] for k in shared})
    del reference, ref, own
    initialization = dict(model='adaptive_softmax',seed=seed,full_state_sha256=initial,common_state_sha256=common,
        fresh_weights=True,parameters=sum(p.numel() for p in student.parameters()))
    check_student_initialization(initialization, control, seed)
    student = student.cuda(); torch.manual_seed(seed)
    return student, initialization

def parent_epoch_order(parent_root, control, epoch):
    # A shorter NoKD fit provides comparison only for shared epochs; do not invent the rest.
    assert type(epoch) is int and 0 <= epoch < 60
    completed = control['receipt']['native_fit_result']['epochs_completed']
    if epoch >= completed: return None
    name = 'train_order_epoch%03d.npy'%epoch; path = Path(parent_root)/name
    match_file(path, control['members'][name]); order = np.load(path, allow_pickle=False)
    assert order.dtype == np.int64 and order.shape == (5859,) and np.array_equal(np.sort(order), np.arange(5859))
    return order.tolist()

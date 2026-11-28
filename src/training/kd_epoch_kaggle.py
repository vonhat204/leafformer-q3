"""Kaggle-only matched KD epoch core; no fit or release entrypoint.

Parent trainer, recipe and objective are unchanged. Full paired fit integration,
runtime verification and a separate KD release remain mandatory.
"""
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Never import on laptop'
import hashlib, pickle, random
import numpy as np
import torch
from controlled_training_components import supervised_loss
from kaggle_controlled_trainer import state_hash
from kd_objective_kaggle import objective

def rng_fingerprint():
    h=hashlib.sha256()
    h.update(torch.get_rng_state().numpy().tobytes())
    for state in torch.cuda.get_rng_state_all():h.update(state.cpu().numpy().tobytes())
    h.update(pickle.dumps(random.getstate(),protocol=4))
    h.update(pickle.dumps(np.random.get_state(),protocol=4))
    return h.hexdigest()

def teacher_forward_without_rng_change(teacher,x):
    assert not any(module.training for module in teacher.modules())
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in teacher.parameters())
    before=rng_fingerprint()
    with torch.no_grad():zt=teacher(x)
    assert before==rng_fingerprint(),'Teacher changed random stream for the student'
    assert zt.dtype==torch.float32 and zt.shape==(x.shape[0],12) and not zt.requires_grad
    assert bool(torch.isfinite(zt).all())
    return zt

def train_kd_one_epoch(student,teacher,data,optimizer,expected_count,expected_order=None,coefficient=0.45):
    """coefficient=0 exists solely for the exact NoKD runtime control check."""
    assert coefficient in (0.,0.45),'No KD coefficient search'
    student.train();teacher.eval();teacher.requires_grad_(False)
    assert all(p.grad is None for p in teacher.parameters())
    teacher_before=state_hash(teacher.state_dict())
    order=[];n=0;steps=0;supervised_sum=0.;kd_sum=0.;weighted_sum=0.;total_sum=0.;max_norm=0.
    for x,y,indices in data:
        x=x.to('cuda',non_blocking=True);y=y.to('cuda',non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Same augmented tensor; teacher forward consumes no student random numbers.
        zt=teacher_forward_without_rng_change(teacher,x) if coefficient else None
        output=student(x);supervised=supervised_loss(output,y,'adaptive_softmax')
        loss,parts=objective(supervised,output[0],zt,temperature=4.,coefficient=coefficient)
        assert bool(torch.isfinite(loss))
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
        assert all(p.grad is None for p in teacher.parameters()),'Teacher received gradient'
        optimizer.step();steps+=1;batch=len(y);n+=batch;order.extend(indices.tolist())
        supervised_sum+=float(parts['supervised'])*batch;total_sum+=float(loss.detach())*batch
        if coefficient:
            kd_sum+=float(parts['kd_unweighted'])*batch;weighted_sum+=float(parts['kd_weighted'])*batch
        max_norm=max(max_norm,float(norm.item()))
    assert sorted(order)==list(range(expected_count)) and n==expected_count
    if expected_order is not None:assert order==expected_order,'Paired NoKD sample order differs'
    teacher_after=state_hash(teacher.state_dict());assert teacher_before==teacher_after,'Teacher state changed'
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    return dict(loss=total_sum/n,supervised_loss=supervised_sum/n,kd_unweighted_loss=kd_sum/n,
        kd_weighted_loss=weighted_sum/n,order=order,samples=n,steps=steps,max_unclipped_gradient_norm=max_norm,
        teacher_before=teacher_before,teacher_after=teacher_after,teacher_rng_unchanged=True,
        coefficient=coefficient,temperature=4.,parent_order_compared=expected_order is not None)

"""Prepared KD full-fit source. No KD release, submitted notebook or runtime proof.

The future bootstrap must hash-check the payload BEFORE importing this module.
Research entrypoint requires a separate real release and exact runtime evidence.
run_paired_epochs is also accessible to a future synthetic-only runtime harness;
that route explicitly labels every saved checkpoint/result as synthetic.
"""
from pathlib import Path
assert Path('/kaggle/input').is_dir(), 'Never import or execute on laptop'
import datetime, json, os, time, traceback, zipfile
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
import numpy as np
import torch
from controlled_training_components import make_optimizer, make_scheduler
from kaggle_controlled_trainer import (
    read, save, file_sha, binding, match_file, state_hash, check_environment,
    CanonicalDataset, loader, evaluate_validation, RECIPE_SHA, CANDIDATE_SHA,
)
from training_rules import require_phase_rows, SelectionState
from kd_epoch_kaggle import train_kd_one_epoch
from kd_parent_loading_kaggle import (
    validate_parent_inputs, load_frozen_teacher, new_matched_student, parent_epoch_order,
)
from kd_fit_contract import check_release, check_epoch_losses, PROTOCOL_SHA, RELEASE_SHA

HERE = Path(__file__).resolve().parent

def load_locked_cache(base_release):
    recipe = read(HERE/'TRAINING_RECIPE.json'); candidate = read(HERE/'CANDIDATE_ASSIGNMENT.json')
    assert file_sha(HERE/'TRAINING_RECIPE.json') == RECIPE_SHA
    assert file_sha(HERE/'CANDIDATE_ASSIGNMENT.json') == CANDIDATE_SHA
    indices = list(Path('/kaggle/input').glob('**/CACHE_INDEX.json'))
    assert len(indices) == 1, 'Attach exactly one verified n05 cache output'
    root = indices[0].parent
    for name in ('CACHE_INDEX.json', 'RESULT.json', 'canonical_uint8_train.npy', 'canonical_uint8_val.npy'):
        match_file(root/name, base_release['cache_files'][name])
    result = read(root/'RESULT.json')
    assert result['status'] == 'COMPLETE_CANONICAL_CACHE_NOT_TRAINING_RELEASE' and result['images'] == 8370 and not result['failures']
    index = read(indices[0]); assert index['candidate_sha256'] == CANDIDATE_SHA
    assert len(index['rows']) == len(candidate['rows']) == 8370
    for a, b in zip(index['rows'], candidate['rows']):
        assert all(a[k] == b[k] for k in ('relative_path','sha256','bytes','label_folder','candidate_group','split'))
        assert a['class_index'] == recipe['class_order'].index(a['label_folder'])
    phases = {s:[r for r in index['rows'] if r['split'] == s] for s in ('train','val')}
    assert len(phases['train']) == 5859 and len(phases['val']) == 1258
    for phase, rows in phases.items(): require_phase_rows(rows, phase)
    for key in ('sha256', 'candidate_group'):
        assert not {r[key] for r in phases['train']} & {r[key] for r in phases['val']}
    return root, phases

def save_checkpoint(path, student, optimizer, scheduler, selection, epoch, train_gen, val_gen, job, provenance):
    data = dict(model_state=student.state_dict(), optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(), selection=selection, epoch=epoch, job=job,
        provenance=provenance, cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
        shuffle_rng=train_gen.get_state(), validation_loader_rng=val_gen.get_state())
    temp = path.with_suffix('.writing'); torch.save(data, temp); os.replace(temp, path)

def run_paired_epochs(out, student, teacher, train_set, val_set, val_rows, job,
                      provenance, expected_order, start, max_epochs=60, synthetic=False):
    """Shared saved-record loop. Synthetic harness uses <=35 samples, <=2 epochs.

    Synthetic calls cannot be mistaken for the research entrypoint by saved
    provenance/status. They do not create a KD release or use research parents.
    """
    if synthetic:
        assert provenance == {'mode':'SYNTHETIC_RUNTIME_ONLY', 'research_weights_reusable':False}
        assert job['job_id'].startswith('synthetic_') and 1 <= max_epochs <= 2
        assert 1 <= len(train_set) <= 35 and 1 <= len(val_set) <= 35
    else:
        assert provenance['mode'] == 'RELEASED_MATCHED_KD_INTERNAL_R1'
        assert max_epochs == job['max_epochs'] == 60 and len(train_set) == 5859 and len(val_set) == 1258
    assert job['resume_checkpoint'] is None and job['test_evaluation'] is False
    assert len(val_rows) == len(val_set)
    seed = job['seed']; optimizer = make_optimizer(student); scheduler = make_scheduler(optimizer)
    train_gen = torch.Generator().manual_seed(seed); val_gen = torch.Generator().manual_seed(seed+1000003)
    train_loader = loader(train_set, train_gen, True); val_loader = loader(val_set, val_gen, False)
    selection = SelectionState(patience=15); history = []; steps = 0; compared_epochs = []
    frozen_teacher = state_hash(teacher.state_dict())
    torch.cuda.reset_peak_memory_stats()
    status = 'COMPLETED_MAX_EPOCHS'
    for epoch in range(max_epochs):
        elapsed = time.monotonic()-start
        estimated = max([h['epoch_seconds'] for h in history], default=0.)
        if elapsed+estimated+job['save_reserve_seconds'] >= job['max_wall_seconds']:
            status = 'PARTIAL_TIME_BUDGET_NOT_COMPLETE'; break
        t0 = time.monotonic(); train_set.epoch = epoch
        lr = float(optimizer.param_groups[0]['lr']); order = expected_order(epoch)
        trained = train_kd_one_epoch(student, teacher, train_loader, optimizer, len(train_set), expected_order=order, coefficient=.45)
        check_epoch_losses(trained)
        assert trained['teacher_before'] == trained['teacher_after'] == frozen_teacher
        assert trained['steps'] == (len(train_set)+31)//32
        if order is not None: compared_epochs.append(epoch)
        steps += trained['steps']
        np.save(out/('train_order_epoch%03d.npy'%epoch), np.array(trained['order'], dtype=np.int64), allow_pickle=False)
        validation = evaluate_validation(student, val_loader, val_rows, 'adaptive_softmax', out/('validation_epoch%03d.npz'%epoch))
        decision = selection.observe(epoch, validation['macro_f1'])
        scheduler.step(); torch.cuda.synchronize()
        record = dict(epoch=epoch, train_loss=trained['loss'], supervised_loss=trained['supervised_loss'],
            kd_unweighted_loss=trained['kd_unweighted_loss'], kd_weighted_loss=trained['kd_weighted_loss'],
            coefficient=.45, temperature=4., lr=lr, next_lr=float(optimizer.param_groups[0]['lr']),
            validation=validation, selection=decision, epoch_seconds=time.monotonic()-t0,
            optimizer_steps=steps, training_samples=trained['samples'], validation_samples=len(val_set),
            max_unclipped_gradient_norm=trained['max_unclipped_gradient_norm'],
            teacher_before=trained['teacher_before'], teacher_after=trained['teacher_after'],
            teacher_rng_unchanged=trained['teacher_rng_unchanged'], parent_order_compared=order is not None,
            synthetic_runtime=synthetic)
        history.append(record); save(out/'EPOCHS.json', history)
        save_checkpoint(out/'last.pth', student, optimizer, scheduler, decision['state'], epoch, train_gen, val_gen, job, provenance)
        if decision['improved']:
            torch.save(dict(model_state=student.state_dict(), epoch=epoch, validation=validation,
                job=job, provenance=provenance, synthetic_runtime=synthetic), out/'best.writing')
            os.replace(out/'best.writing', out/'best.pth')
        save(out/'PROGRESS.json', dict(status='TRAINING', job=job, epoch=epoch, best_epoch=selection.best_epoch,
            best_validation_macro_f1=selection.best_score, elapsed_seconds=time.monotonic()-start, synthetic_runtime=synthetic))
        print(json.dumps(record), flush=True)
        if decision['stop']: status = 'COMPLETED_EARLY_STOPPING'; break
    teacher_final = state_hash(teacher.state_dict()); assert teacher_final == frozen_teacher
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    result = dict(status=('SYNTHETIC_'+status if synthetic else status), job=job, provenance=provenance,
        epochs_completed=len(history), optimizer_steps=steps, best_epoch=selection.best_epoch,
        best_validation_macro_f1=selection.best_score, compared_parent_epochs=compared_epochs,
        teacher_state_initial=frozen_teacher, teacher_state_final=teacher_final,
        teacher_gradients_absent=True, test_images_opened=0, test_predictions=0,
        elapsed_seconds=time.monotonic()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), synthetic_runtime=synthetic,
        limitation='Secondary internal reference-label KD comparison; no biological independence or external accuracy claim')
    save(out/'KD_FIT_RESULT.json', result)
    return result

def fit(out):
    start = time.monotonic()
    release = read(HERE/'KD_RELEASE.json'); job = read(HERE/'KD_JOB.json')
    release_sha = file_sha(HERE/'KD_RELEASE.json')
    # Only files named by a separate future release can enter the research fit.
    from kd_fit_contract import check_source_names
    check_source_names(release['source_files'])
    for name, expected in release['source_files'].items(): match_file(HERE/name, expected)
    assert file_sha(HERE/'KD_PROTOCOL.json') == PROTOCOL_SHA
    assert file_sha(HERE/'EXPERIMENT_RELEASE.json') == RELEASE_SHA
    base = read(HERE/'EXPERIMENT_RELEASE.json'); protocol = read(HERE/'KD_PROTOCOL.json')
    for name in ('kd_objective_kaggle.py',): match_file(HERE/name, protocol['source_files'][name])
    teacher_record, control = check_release(release, job, base, read(HERE/'BASE_FIT_RECEIPTS.json'),
        read(HERE/'PARENT_EVIDENCE.json'), read(HERE/'KD_RUNTIME_VERIFICATION.json'), release_sha)
    env = check_environment(read(HERE/'ENVIRONMENT_LOCK.json'))
    save(out/'ENVIRONMENT_ACTUAL.json', env)
    cache_root, phases = load_locked_cache(base)
    save(out/'PHASE_INDEX.json', dict(train=phases['train'], val=phases['val'], test_images_opened=0))
    seed = job['seed']; roots = job['parent_input_roots']
    control_root = validate_parent_inputs(roots[job['control_job']], control, 'adaptive_softmax', seed, phases)
    teacher, teacher_binding = load_frozen_teacher(roots[job['teacher_job']], teacher_record, seed, phases)
    # Teacher loading must precede the exact NoKD student RNG reset/initialization.
    student, initialization = new_matched_student(control, seed)
    save(out/'INITIALIZATION.json', initialization)
    provenance = dict(mode='RELEASED_MATCHED_KD_INTERNAL_R1', kd_release_sha256=release_sha,
        protocol_sha256=PROTOCOL_SHA, parent_release_sha256=RELEASE_SHA, recipe_sha256=RECIPE_SHA,
        teacher=teacher_binding, control_job=job['control_job'],
        control_initialization=control['receipt']['initialization'],
        parent_evidence=release['source_files']['PARENT_EVIDENCE.json'],
        runtime_verification=release['source_files']['KD_RUNTIME_VERIFICATION.json'],
        original_audit='FAIL_PRESERVED', biological_independence_established=False,
        expert_labels_validated=False, research_weights_reusable=True)
    save(out/'PARENT_BINDING.json', provenance)
    train_set = CanonicalDataset(cache_root, phases['train'], 'train', seed)
    val_set = CanonicalDataset(cache_root, phases['val'], 'val', seed)
    result = run_paired_epochs(out, student, teacher, train_set, val_set, phases['val'], job, provenance,
        lambda epoch: parent_epoch_order(control_root, control, epoch), start)
    common_epochs = min(result['epochs_completed'], control['receipt']['native_fit_result']['epochs_completed'])
    assert result['compared_parent_epochs'] == list(range(common_epochs))
    return result

def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path('/kaggle/working')/('LeafFormer_matched_KD_fit_'+stamp); out.mkdir(exist_ok=False)
    failed = False
    try:
        for path in HERE.iterdir():
            if path.is_file(): (out/path.name).write_bytes(path.read_bytes())
        fit(out)
    except BaseException:
        failed = True
        save(out/'FAILURE.json', dict(traceback=traceback.format_exc(), status='FAILED_PRESERVED_NOT_COMPLETE'))
    finally:
        records = [dict(path=p.relative_to(out).as_posix(), **binding(p)) for p in sorted(out.rglob('*')) if p.is_file()]
        save(out/'OUTPUT_MANIFEST.json', dict(files=records))
        package = out.with_suffix('.zip')
        with zipfile.ZipFile(package, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(out.rglob('*')):
                if path.is_file(): archive.write(path, path.relative_to(out).as_posix())
        print(json.dumps(dict(native_zip=package.name, **binding(package), failed=failed)), flush=True)
    if failed: raise RuntimeError('KD fit failed; available artifacts preserved')

if __name__ == '__main__': main()

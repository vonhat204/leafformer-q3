"""Pure contracts for a FUTURE KD release. This module never issues a release."""
import math
from pathlib import PurePosixPath
from parent_contract import check_parent, require, RELEASE_SHA, RECIPE_SHA

PROTOCOL_SHA = 'bb21dca0c5bf4b5a4dfcf34e6eebc5c514b798ddc00e3176dc256e118b988640'
SEEDS = (42, 123, 2026)
KD_IDS = ['adaptive_kd_seed'+str(seed) for seed in SEEDS]
RUNTIME_GATES = {
    'zero_coefficient_exact_update', 'loss_gradient_reference', 'teacher_frozen_rng',
    'batch32_memory', 'actual_parent_weights_only_and_initialization',
    'sampler_augmentation_binding', 'paired_full_loop_saved_records',
}
REQUIRED_FILES = {
    'EXPERIMENT_RELEASE.json', 'TRAINING_RECIPE.json', 'ENVIRONMENT_LOCK.json',
    'CANDIDATE_ASSIGNMENT.json', 'QUALIFICATION.json', 'KD_PROTOCOL.json',
    'BASE_FIT_RECEIPTS.json', 'PARENT_EVIDENCE.json', 'KD_RUNTIME_VERIFICATION.json',
    'leafformer_locked_architecture.py', 'controlled_fusion.py',
    'controlled_training_components.py', 'cache_primitives.py', 'training_rules.py',
    'kaggle_controlled_trainer.py', 'kd_objective_kaggle.py', 'kd_epoch_kaggle.py',
    'parent_contract.py', 'kd_parent_loading_kaggle.py', 'kd_fit_contract.py',
    'kaggle_kd_full_fit.py',
}

def check_binding(binding):
    require(type(binding['bytes']) is int and binding['bytes'] > 0, 'Invalid byte count')
    value = binding['sha256']
    require(isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value), 'Invalid SHA256')

def check_source_names(sources):
    require(REQUIRED_FILES.issubset(sources), 'Missing locked dependency')
    for name, binding in sources.items():
        require(isinstance(name, str) and PurePosixPath(name).name == name and '\\' not in name and ':' not in name and name not in ('.', '..'), 'Unsafe source path')
        require(name not in ('KD_RELEASE.json', 'KD_JOB.json'), 'Self-referential or variable source lock')
        check_binding(binding)

def check_base_receipts(records, base_release):
    plan = {x['job_id']: x for x in base_release['run_plan']}
    require(len(plan) == len(records) == 15 and set(plan) == set(base_release['allowed_job_ids']), 'All 15 base fits required')
    seen = set()
    for r in records:
        job = r['job']; fit = r['native_fit_result']; ident = job['job_id']
        require(ident in plan and ident not in seen, 'Missing/duplicate/unplanned base fit'); seen.add(ident)
        require(all(job[k] == plan[ident][k] for k in ('model', 'seed')), 'Base identity mismatch')
        require(r['status'] == 'VERIFIED_SAVED_COMPLETE_FIT' and r['complete_fit'] is True and r['verification_errors'] == [], 'Base fit not verified complete')
        require(r['private'] is True and str(r['run_id']).isdigit() and r['kaggle_version'] == 1, 'Base run identity/privacy mismatch')
        require(fit['status'] in ('COMPLETED_MAX_EPOCHS', 'COMPLETED_EARLY_STOPPING'), 'Partial base fit')
        require(fit['job'] == job and job['release_sha256'] == fit['release_sha256'] == RELEASE_SHA and fit['recipe_sha256'] == RECIPE_SHA, 'Base provenance mismatch')
        require(job['resume_checkpoint'] is None and job['test_evaluation'] is False, 'Resume/test exposure')
        require(fit['test_images_opened'] == fit['test_predictions'] == r['test_predictions'] == 0 and r['test_accuracy_established'] is False, 'Test exposure')
        require(1 <= fit['epochs_completed'] <= 60 and fit['optimizer_steps'] == 184 * fit['epochs_completed'], 'Base epoch accounting')
        require(0 <= fit['best_epoch'] < fit['epochs_completed'] and r['selected_epoch_zero_based'] == fit['best_epoch'] and r['selected_validation']['n'] == 1258, 'Base selection mismatch')
        require(r['original_audit'] == 'FAIL_PRESERVED' and r['biological_independence_established'] is False, 'Scope changed')
        for key in ('native', 'executed_notebook'): check_binding(r[key])
    return {r['job']['job_id']: r for r in records}

def check_release(release, job, base_release, receipts, evidence, runtime, release_sha):
    require(release['status'] == 'RELEASED_MATCHED_KD_INTERNAL_R1' and release['training_allowed'] is True, 'No separate KD release')
    require(release['synthetic_fixture'] is False and release['test_evaluation_allowed'] is False, 'Fixture/test release rejected')
    require(release['protocol_sha256'] == PROTOCOL_SHA and release['parent_release_sha256'] == RELEASE_SHA and release['recipe_sha256'] == RECIPE_SHA, 'Protocol changed')
    require(release['original_audit'] == 'FAIL_PRESERVED' and all(release[k] is False for k in ('expert_labels_validated', 'biological_independence_established', 'untouched_external_test')), 'Scope changed')
    require(release['allowed_job_ids'] == KD_IDS and release['max_concurrent_gpu'] == 1 and release['quota_purchases'] is False, 'Execution policy changed')
    check_source_names(release['source_files'])
    for name, locked in base_release['source_files'].items():
        require(all(release['source_files'][name][k] == locked[k] for k in ('bytes', 'sha256')), 'Parent source changed')
    require(release['source_files']['EXPERIMENT_RELEASE.json']['sha256'] == RELEASE_SHA and release['source_files']['KD_PROTOCOL.json']['sha256'] == PROTOCOL_SHA, 'Parent/protocol bytes changed')
    by_id = check_base_receipts(receipts, base_release)
    require(evidence['errors'] == [] and evidence['verified_parent_count'] == evidence['required_parent_count'] == 6 and len(evidence['parents']) == 6 and not evidence['pending'], 'Six parents required')
    parents = {}
    for record in evidence['parents']:
        pjob = record['receipt']['job']; ident = pjob['job_id']
        check_parent(record, pjob['model'], pjob['seed'])
        require(ident not in parents and record['receipt'] == by_id[ident], 'Parent receipt differs/duplicated')
        parents[ident] = record
    require(set(parents) == {model+'_seed'+str(seed) for seed in SEEDS for model in ('adaptive_softmax', 'efficientnet_v2_s')}, 'Parent coverage mismatch')
    require(runtime['status'] == 'VERIFIED_SAVED_KD_PAIRED_RUNTIME' and runtime['verification_errors'] == [] and runtime['synthetic_fixture'] is False and runtime['actual_kaggle_runtime_verified'] is True, 'Runtime not verified')
    require(set(runtime['passed_gates']) == RUNTIME_GATES and runtime['parent_evidence_sha256'] == release['source_files']['PARENT_EVIDENCE.json']['sha256'], 'Incomplete/unbound runtime checks')
    require(runtime['test_images_opened'] == runtime['test_predictions'] == 0, 'Runtime test exposure')
    require(str(runtime['run_id']).isdigit() and runtime['private'] is True and runtime['cuda_visible_devices'] == '0', 'Runtime run/privacy/GPU mismatch')
    require(runtime['environment_lock_sha256'] == release['source_files']['ENVIRONMENT_LOCK.json']['sha256'], 'Runtime environment differs')
    for key in ('native', 'executed_notebook'): check_binding(runtime[key])
    # A future runtime receipt must bind the exact shipped training code, not just similarly named checks.
    for name in REQUIRED_FILES:
        if name.endswith('.py'):
            require(runtime['verified_source_sha256'][name] == release['source_files'][name]['sha256'], 'Runtime source differs')
    require(type(job['seed']) is int and job['seed'] in SEEDS and job['job_id'] == 'adaptive_kd_seed'+str(job['seed']), 'Unplanned KD job')
    seed = job['seed']
    require(job['student'] == 'adaptive_softmax' and job['teacher_job'] == 'efficientnet_v2_s_seed'+str(seed) and job['control_job'] == 'adaptive_softmax_seed'+str(seed), 'Mismatched teacher/control seed')
    require(job['release_sha256'] == release_sha and job['resume_checkpoint'] is None and job['test_evaluation'] is False, 'Job release/resume/test mismatch')
    require(job['coefficient'] == .45 and job['temperature'] == 4. and job['max_epochs'] == 60 and job['patience'] == 15, 'Objective or stopping policy changed')
    require(job['max_wall_seconds'] == 7200 and job['save_reserve_seconds'] == 300, 'Budget changed')
    roots = job['parent_input_roots']
    require(set(roots) == {job['teacher_job'], job['control_job']} and len(set(roots.values())) == 2, 'Parent input mapping mismatch')
    for root in roots.values():
        p = PurePosixPath(root)
        require(isinstance(root, str) and root.startswith('/kaggle/input/') and '..' not in p.parts and '\\' not in root and ':' not in root, 'Unsafe parent root')
    return parents[job['teacher_job']], parents[job['control_job']]

def check_epoch_losses(trained):
    keys = ('loss', 'supervised_loss', 'kd_unweighted_loss', 'kd_weighted_loss', 'max_unclipped_gradient_norm')
    require(all(math.isfinite(trained[k]) for k in keys), 'Nonfinite loss/gradient')
    # FP32 summation can produce small cancellation differences; this verifies bookkeeping, not the gradient.
    require(abs(trained['kd_weighted_loss'] - .45 * trained['kd_unweighted_loss']) <= 1e-5, 'KD weighting mismatch')
    require(abs(trained['loss'] - trained['supervised_loss'] - trained['kd_weighted_loss']) <= 1e-5, 'Total loss mismatch')
    require(trained['coefficient'] == .45 and trained['temperature'] == 4., 'Loss constants changed')
    require(trained['teacher_before'] == trained['teacher_after'] and trained['teacher_rng_unchanged'] is True, 'Teacher mutation')

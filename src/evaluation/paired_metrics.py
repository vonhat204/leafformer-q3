"""Numerical analysis only. No checkpoint, image, Torch or inference operations."""
import hashlib,math
import numpy as np

def validate_labels(values,classes=12):
    a=np.asarray(values)
    if a.ndim!=1 or a.size==0 or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>=classes):
        raise ValueError('Expected nonempty integer class IDs within frozen class order')
    return a.astype(np.int64,copy=False)

def from_confusion(confusion):
    c=np.asarray(confusion,dtype=np.float64)
    if c.shape!=(12,12) or not np.isfinite(c).all() or np.any(c<0) or c.sum()<=0:
        raise ValueError('Expected nonnegative finite 12x12 confusion with positive total')
    tp=c.diagonal();support=c.sum(axis=1);predicted=c.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(12),where=predicted>0)
    recall=np.divide(tp,support,out=np.zeros(12),where=support>0)
    f1=np.divide(2*tp,predicted+support,out=np.zeros(12),where=predicted+support>0)
    return dict(n=float(c.sum()),accuracy=float(tp.sum()/c.sum()),macro_f1=float(f1.mean()),
        precision=precision.tolist(),recall=recall.tolist(),per_class_f1=f1.tolist(),support=support.tolist(),confusion=c.tolist())

def scores(truth,prediction,weights=None):
    y=validate_labels(truth);p=validate_labels(prediction)
    if y.shape!=p.shape:raise ValueError('Prediction and truth lengths differ')
    w=np.ones(len(y),dtype=np.float64) if weights is None else np.asarray(weights,dtype=np.float64)
    if w.shape!=y.shape or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError('Invalid sample weights')
    c=np.bincount(12*y+p,weights=w,minlength=144).reshape(12,12)
    return from_confusion(c)

def align_records(expected_ids,expected_truth,records):
    if len(expected_ids)!=len(set(expected_ids)) or not expected_ids:
        raise ValueError('Cohort IDs must be unique and nonempty')
    y=validate_labels(expected_truth)
    if len(y)!=len(expected_ids):raise ValueError('Cohort length mismatch')
    actual=[r['sample_id'] for r in records]
    if len(actual)!=len(set(actual)) or set(actual)!=set(expected_ids):
        raise ValueError('Missing, extra or duplicate prediction IDs')
    lookup={r['sample_id']:r for r in records}
    prediction=[]
    for sid,truth in zip(expected_ids,y):
        r=lookup[sid]
        if type(r['truth']) is not int or r['truth']!=int(truth):raise ValueError('Reference labels must match frozen cohort')
        if type(r['prediction']) is not int:raise ValueError('Prediction must be an integer')
        prediction.append(r['prediction'])
    return validate_labels(prediction)

def paired_group_interval(truth,left,right,group_ids,repetitions=2000,bootstrap_seed=20261015):
    y=validate_labels(truth);a=np.asarray(left);b=np.asarray(right)
    if a.shape!=b.shape or a.shape!=(3,len(y)):
        raise ValueError('Exactly three paired, prespecified seeds required')
    for row in list(a)+list(b):validate_labels(row)
    if len(group_ids)!=len(y) or any(not isinstance(g,str) or not g for g in group_ids):
        raise ValueError('Each image requires a nonempty group ID')
    if type(repetitions) is not int or repetitions<2:raise ValueError('Need at least two bootstrap repetitions')
    groups=sorted(set(group_ids));lookup={g:i for i,g in enumerate(groups)}
    gi=np.array([lookup[g] for g in group_ids],dtype=np.int64)
    left_scores=[scores(y,row) for row in a];right_scores=[scores(y,row) for row in b]
    differences=np.array([x['macro_f1']-z['macro_f1'] for x,z in zip(left_scores,right_scores)])
    rng=np.random.Generator(np.random.PCG64(bootstrap_seed));draws=np.zeros(repetitions)
    sample_hash=hashlib.sha256()
    for k in range(repetitions):
        sampled=rng.integers(0,len(groups),size=len(groups),dtype=np.int64)
        sample_hash.update(sampled.astype('<i8',copy=False).tobytes())
        counts=np.bincount(sampled,minlength=len(groups));w=counts[gi]
        # Identical sampled groups and weights are used for every model and seed.
        draws[k]=np.mean([scores(y,p,w)['macro_f1']-scores(y,q,w)['macro_f1'] for p,q in zip(a,b)])
    low,high=np.quantile(draws,[.025,.975],method='linear')
    return dict(metric='macro_f1',seed_order=[42,123,2026],per_seed_delta=differences.tolist(),
        mean_delta=float(differences.mean()),seed_sample_sd=float(differences.std(ddof=1)),
        interval=[float(low),float(high)],interval_type='Conditional paired recorded-group percentile resampling interval',
        repetitions=repetitions,bootstrap_seed=bootstrap_seed,bootstrap_rng='NumPy PCG64',
        resampled_group_count=len(groups),test_images=len(y),sample_index_sha256=sample_hash.hexdigest(),
        missing_class_rule='Always average all 12 classes; undefined class F1 = 0; do not reject replicates.',
        inference_limit='Conditional on observed images, reference labels, recorded groups and the three fixed seeds. Does not establish biological independence or population generalization.',
        multiplicity='Two primary descriptive contrasts; no unadjusted significance declaration or seed cherry-picking.',
        left=left_scores,right=right_scores,numpy_version=np.__version__)

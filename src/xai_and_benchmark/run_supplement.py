"""Supplementary fixed-checkpoint inference. Run ONLY inside an authorized private Kaggle notebook."""
from pathlib import Path
if not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir():
    raise RuntimeError('KAGGLE ONLY. Do not run or import this module on the local computer.')

import collections, hashlib, inspect, io, json, os, platform, sys, time, traceback, zipfile
from datetime import datetime, timezone
os.environ['CUDA_VISIBLE_DEVICES']='0'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
import torchvision
import sklearn
from sklearn.linear_model import Ridge
from torch.utils.flop_counter import FlopCounterMode, flop_registry
from torch.utils._python_dispatch import TorchDispatchMode

WORK=Path('/kaggle/working/jei_supplement_r1')
WORK.mkdir(exist_ok=False)
OUT=WORK/'results';OUT.mkdir()
START=time.perf_counter()
DEADLINE=START+7020

def now():return datetime.now(timezone.utc).isoformat()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def budget():
    if time.perf_counter()>DEADLINE:raise TimeoutError('Declared inference budget reached; retain completed and failed tasks.')
def state_sha(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def main_logits(model,tensor):
    out=model(tensor)
    return out[0] if isinstance(out,(tuple,list)) else out

class OperatorRecorder(TorchDispatchMode):
    def __init__(self):super().__init__();self.calls=collections.Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.calls[str(func._overloadpacket)]+=1
        return func(*args,**(kwargs or {}))

def load_inputs(expected_package_sha,expected_manifest_sha):
    candidates=list(Path('/kaggle/input').rglob('INPUT_PACKAGE.zip'))
    matches=[p for p in candidates if fsha(p)==expected_package_sha]
    if len(matches)>1:raise ValueError('Multiple identical attached input packages; resolve input scope first')
    root=WORK/'inputs';root.mkdir()
    if matches:
      with zipfile.ZipFile(matches[0]) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP members')
        manifest_raw=z.read('INPUT_MANIFEST.json')
        assert sha(manifest_raw)==expected_manifest_sha
        manifest=json.loads(manifest_raw)
        if set(names)!=set(manifest['entries'])|{'INPUT_MANIFEST.json'}:raise ValueError('Unmanifested input members')
        for name,binding in manifest['entries'].items():
            rel=Path(name)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe ZIP member')
            raw=z.read(name)
            if len(raw)!=binding['bytes'] or sha(raw)!=binding['sha256']:raise ValueError('Input binding mismatch: '+name)
            p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
      origin=str(matches[0]);transport='exact ZIP hash and all member hashes'
    else:
      # Kaggle may automatically expand the uploaded ZIP. Verify the exact manifest
      # and every bound file before executing any attached source.
      found=[p for p in Path('/kaggle/input').rglob('INPUT_MANIFEST.json') if fsha(p)==expected_manifest_sha]
      if len(found)!=1:raise ValueError('Need exactly one input ZIP or expanded locked input manifest')
      manifest=json.loads(found[0].read_text())
      for name,binding in manifest['entries'].items():
        rel=Path(name)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe input member')
        raw=(found[0].parent/rel).read_bytes()
        if len(raw)!=binding['bytes'] or sha(raw)!=binding['sha256']:raise ValueError('Expanded input binding mismatch: '+name)
        p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
      origin=str(found[0]);transport='expanded exact manifest and all member hashes; archive transport not observed'
    protocol=json.loads((root/'PROTOCOL.json').read_text())
    assert fsha(root/'PROTOCOL.json')==manifest['protocol_sha256']
    assert protocol['training_allowed'] is False and protocol['weight_updates_allowed'] is False
    dump(OUT/'INPUT_BINDINGS.json',{'expected_package_sha256':expected_package_sha,'manifest_sha256':expected_manifest_sha,'input_path':origin,'verification':transport,'manifest':manifest,'verified_utc':now()})
    dump(OUT/'PROTOCOL.json',protocol)
    sys.path.insert(0,str(root/'source'))
    return root,protocol

def load_checkpoint(root,p,c):
    from controlled_training_components import new_model
    path=root/c['file']
    assert fsha(path)==c['checkpoint']['sha256']
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['epoch']==c['epoch']
    assert all(ck['job'][k]==c[k] for k in ['job_id','model','seed'])
    assert ck['recipe_sha256']==p['recipe_sha256'] and ck['release_sha256']==p['release_sha256']
    assert ck['validation']==c['selected_validation']
    model=new_model(c['model'],c['seed'])
    loaded=model.load_state_dict(ck['model_state'],strict=True)
    assert not loaded.missing_keys and not loaded.unexpected_keys
    assert all(torch.isfinite(t).all().item() for t in model.state_dict().values())
    del ck
    model.requires_grad_(False);model.eval();model.to('cuda:0')
    assert not model.training and all(not t.requires_grad for t in model.parameters())
    return model

def benchmark(model,c):
    budget()
    b=OUT/c['job_id'];b.mkdir(exist_ok=True)
    x=((torch.arange(3*224*224,device='cuda:0',dtype=torch.int64)%251).float()/62.5-2).reshape(1,3,224,224)
    with torch.inference_mode():
        for _ in range(100):main_logits(model,x)
        torch.cuda.synchronize()
        recorder=OperatorRecorder()
        with recorder,FlopCounterMode(display=False) as counter:sample=main_logits(model,x)
        assert sample.shape==(1,12) and torch.isfinite(sample).all().item()
        flops=int(counter.get_total_flops())
        byop={str(k):int(v) for k,v in counter.get_flop_counts()['Global'].items()}
        assert flops>0 and sum(byop.values())==flops
        registry={str(k) for k in flop_registry}
        uncounted={k:v for k,v in recorder.calls.items() if k not in registry}
        # All operations are listed; uncounted view/norm/activation ops are not silently called zero-cost.
        events=[];wall=[];blocks=[]
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for block in range(5):
            budget()
            for _ in range(200):
                torch.cuda.synchronize();t=time.perf_counter();start.record()
                sample=main_logits(model,x)
                end.record();torch.cuda.synchronize()
                wall.append((time.perf_counter()-t)*1000);events.append(start.elapsed_time(end));blocks.append(block)
        assert len(events)==1000 and np.all(np.isfinite(events)) and np.min(events)>0
    np.savez_compressed(b/'BENCHMARK_RAW.npz',cuda_ms=np.asarray(events),wall_ms=np.asarray(wall),block=np.asarray(blocks))
    result={'job_id':c['job_id'],'seed':c['seed'],'model':c['model'],'checkpoint_sha256':c['checkpoint']['sha256'],
            'parameters':sum(t.numel() for t in model.parameters()),'flops_registered_formulas':flops,'gflops_registered_formulas':flops/1e9,
            'operator_flops':byop,'encountered_operator_calls':dict(recorder.calls),'operators_without_registered_formula':uncounted,
            'flops_limit':'Shape-based registered formula counts, not a complete hardware instruction count. One multiply-add counts as two FLOPs; uncounted operators retained above.',
            'cuda_median_ms':float(np.median(events)),'cuda_p95_ms':float(np.quantile(events,.95)),
            'host_wall_median_ms':float(np.median(wall)),'host_wall_p95_ms':float(np.quantile(wall,.95)),
            'block_median_ms':[float(np.median(np.array(events)[np.array(blocks)==i])) for i in range(5)],
            'path':'Full frozen forward including auxiliary heads where present; model only, batch1 FP32; no preprocess, transfers, loading or XAI.',
            'completed_utc':now()}
    dump(b/'BENCHMARK.json',result)
    return result

def predict(model,images):
    from cache_primitives import normalize_uint8
    logits=[]
    for begin in range(0,len(images),32):
        budget()
        batch=np.stack([normalize_uint8(a) for a in images[begin:begin+32]])
        tensor=torch.from_numpy(batch).to('cuda:0')
        with torch.inference_mode():out=main_logits(model,tensor)
        assert out.shape==(len(batch),12) and torch.isfinite(out).all().item()
        logits.append(out.detach().cpu().numpy())
    l=np.concatenate(logits).astype(np.float64);prob=np.exp(l-l.max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
    return l,prob

def score_mask(mask,ref):
    # This function is only used for nonempty references.
    h=int(ref.sum());a=int(mask.sum());inter=int((mask&ref).sum());assert h>0
    return {'iou':inter/(a+h-inter),'dice':2*inter/(a+h),'precision':inter/a if a else 0.0,'recall':inter/h}

def explain(model,c,row,root,human):
    from lime_mask_math import positive_mask,random_area_mask
    budget();ann=row['annotation_id'];begin=time.perf_counter()
    path=OUT/c['job_id']/'xai';path.mkdir(exist_ok=True)
    with np.load(root/row['file'],allow_pickle=False) as d:
        boxed=d['boxed_rgb'];roi=d['roi'].astype(bool);seg=d['segments'];design=d['perturbation_design'];weights=d['kernel_weights']
        assert str(d['image_id'])==row['image_id'] and str(d['image_sha256'])==row['image_sha256']
    assert boxed.shape==(224,224,3) and boxed.dtype==np.uint8
    n=int(seg.max())+1
    assert np.array_equal(np.unique(seg),np.arange(n)) and design.shape==(500,n)
    assert np.all((design==0)|(design==1)) and np.all(design[0]==1) and roi.shape==(224,224)
    distances=1-np.sqrt(design.sum(axis=1)/n)
    assert np.allclose(weights,np.exp(-distances**2/(2*.25**2)),rtol=1e-8,atol=1e-10)
    logits,prob=predict(model,boxed[None]);target=int(logits[0].argmax());base=prob[0]
    pp=[]
    for offset in range(0,500,32):
        visible=design[offset:offset+32,seg].astype(bool)
        perturbed=np.where(visible[:,:,:,None],boxed[None],0).astype(np.uint8)
        pp.append(predict(model,perturbed)[1][:,target])
    values=np.concatenate(pp)
    assert abs(values[0]-base[target])<1e-5
    ridge=Ridge(alpha=1.0,fit_intercept=True,solver='auto')
    ridge.fit(design.astype(np.float64),values,sample_weight=weights)
    co=np.asarray(ridge.coef_,dtype=np.float64);intercept=float(ridge.intercept_)
    fit=intercept+design@co;mean=float(np.average(values,weights=weights))
    sse=float(np.sum(weights*(values-fit)**2));sst=float(np.sum(weights*(values-mean)**2))
    r2=1-sse/sst if sst>0 else (1.0 if sse==0 else 0.0)
    assert np.isclose(r2,ridge.score(design,values,sample_weight=weights),atol=1e-7)
    mask,selected=positive_mask(seg,co,roi,10)
    rng=np.random.Generator(np.random.PCG64(row['random_seed']))
    controls=np.stack([random_area_mask(seg,roi,int(mask.sum()),rng) for _ in range(20)])
    assert all(int(m.sum())==int(mask.sum()) and not np.any(m&~roi) for m in controls)
    deleted=np.repeat(boxed[None],21,axis=0);deleted[0][mask]=0;deleted[1:][controls]=0
    after=predict(model,deleted)[1]
    ref=human.get(ann)
    if ref is not None:assert not np.any(ref&~roi)
    scores=None;random_scores=None
    if ref is not None and ref.any():
        scores=score_mask(mask,ref);random_scores=[score_mask(m,ref) for m in controls]
    record={'annotation_id':ann,'job_id':c['job_id'],'seed':c['seed'],'status':'complete','reference_status':row['status'],
            'primary':row['primary'],'reference_class':row['reference_class'],'image_id':row['image_id'],'image_sha256':row['image_sha256'],
            'target_index':target,'historical_target_index':row['historical_target'],'target_changed':target!=row['historical_target'],
            'correct':target==row['true_index'],'surrogate_r2':float(r2),'surrogate_r2_below_0_5':bool(r2<.5),
            'local_prediction_absolute_error':abs(float(intercept+co.sum())-float(base[target])),
            'mask_pixels':int(mask.sum()),'reference_pixels':int(ref.sum()) if ref is not None else None,
            'roi_pixels':int(roi.sum()),'selected_segments':list(map(int,selected)),'spatial':scores,'random_spatial':random_scores,
            'probability_before':float(base[target]),'probability_after_removal':float(after[0,target]),
            'drop_lime':float(base[target]-after[0,target]),'drop_random_mean':float(np.mean(base[target]-after[1:,target])),
            'elapsed_seconds':time.perf_counter()-begin,'completed_utc':now()}
    arrays=path/(ann+'.npz')
    np.savez_compressed(arrays,coefficients=co,intercept=np.array(intercept),perturbation_probability=values,
                        logits_before=logits[0],probabilities_before=base,probabilities_after=after,
                        target_index=np.array(target),lime_mask=mask,random_masks=controls)
    record['arrays_sha256']=fsha(arrays);dump(path/(ann+'.json'),record)
    return record

def run(expected_package_sha,expected_manifest_sha):
    summary={'status':'STARTED','started_utc':now(),'training_performed':False,'models':[],'case_failures':[]}
    try:
        root,p=load_inputs(expected_package_sha,expected_manifest_sha)
        assert torch.cuda.is_available() and torch.cuda.device_count()==1
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        env={'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,
             'numpy':np.__version__,'sklearn':sklearn.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
             'gpu':torch.cuda.get_device_name(0),'gpu_properties':str(torch.cuda.get_device_properties(0)),
             'visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'tf32':False,'amp':False,'compile':False,
             'flop_counter_source_sha256':sha(inspect.getsource(FlopCounterMode).encode())}
        dump(OUT/'ENVIRONMENT.json',env)
        with np.load(root/'SCORING_MASK_ARRAYS.npz',allow_pickle=False) as d:
            human={str(i):m for i,m in zip(d['annotation_ids'],d['human_masks'])}
        assert len(human)==261
        for c in p['models']:
            budget();model=load_checkpoint(root,p,c);before=state_sha(model)
            row={'job_id':c['job_id'],'checkpoint_sha256':c['checkpoint']['sha256'],'initial_state_sha256':before,'completed_cases':0}
            summary['models'].append(row)
            try:
                row['benchmark']=benchmark(model,c)
                if c['xai']:
                    for case in p['cases']:
                        budget()
                        try:
                            explain(model,c,case,root,human);row['completed_cases']+=1
                        except TimeoutError:raise
                        except Exception as e:
                            failure={'job_id':c['job_id'],'annotation_id':case['annotation_id'],'error':repr(e),'traceback':traceback.format_exc(),'utc':now()}
                            summary['case_failures'].append(failure)
                            dump(OUT/c['job_id']/'xai'/(case['annotation_id']+'.failure.json'),failure)
                        if (row['completed_cases']%24)==0:print(c['job_id'],row['completed_cases'],'cases complete',flush=True)
            finally:
                row['final_state_sha256']=state_sha(model)
                row['unchanged_weights']=row['final_state_sha256']==before
                assert row['unchanged_weights']
                del model;torch.cuda.empty_cache();dump(OUT/'PROGRESS.json',summary)
        expected={c['job_id']:264 if c['xai'] else 0 for c in p['models']}
        complete=not summary['case_failures'] and len(summary['models'])==7 and all(r['completed_cases']==expected[r['job_id']] and r.get('benchmark') and r['unchanged_weights'] for r in summary['models'])
        summary['status']='COMPLETE_AWAITING_INDEPENDENT_OUTPUT_VERIFICATION' if complete else 'PARTIAL_RETAIN_ALL_RESULTS'
    except Exception as e:
        summary['status']='FAILED_OR_PARTIAL_RETAIN_ALL_RESULTS';summary['failure']={'error':repr(e),'traceback':traceback.format_exc()}
    finally:
        summary['finished_utc']=now();summary['elapsed_seconds']=time.perf_counter()-START
        dump(OUT/'RESULT.json',summary)
        manifest={str(f.relative_to(OUT)):{'bytes':f.stat().st_size,'sha256':fsha(f)} for f in sorted(OUT.rglob('*')) if f.is_file()}
        dump(OUT/'OUTPUT_MANIFEST.json',manifest)
        destination=Path('/kaggle/working/LeafFormer_JEI_supplement_r1.zip')
        with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(OUT.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(OUT))
        print('RESULT',summary['status'],flush=True)
        print('OUTPUT',destination.name,destination.stat().st_size,fsha(destination),flush=True)
        print('NO_TRAINING_NO_WEIGHT_UPDATES',flush=True)
    if summary['status']!='COMPLETE_AWAITING_INDEPENDENT_OUTPUT_VERIFICATION':raise RuntimeError(summary['status'])

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: run_supplement.py <verified input ZIP SHA256> <manifest SHA256>')
    run(sys.argv[1],sys.argv[2])

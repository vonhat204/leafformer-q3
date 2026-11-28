"""Kaggle-only full fit runner. Requires explicit hash-bound experiment release and job.

This file is preparation until its loop has a runtime check and release is issued.
It never evaluates the test split, downloads weights, resumes old weights or changes a recipe.
"""
from pathlib import Path
# Locally scoped branch ablation uses this module's helpers.
import collections,datetime,hashlib,inspect,json,os,platform,random,time,traceback,zipfile
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
import numpy as np
import PIL
import torch
import torchvision
from torch.utils.data import Dataset,DataLoader
from controlled_training_components import new_model,supervised_loss,make_optimizer,make_scheduler
from controlled_fusion import MODES,make_model
from cache_primitives import load_reference,cached_tensor
from training_rules import score_labels,require_phase_rows,require_exact_prediction_order,SelectionState

HERE=Path(__file__).resolve().parent
RECIPE_SHA='1c52fbcc3d2db26db8f8db645fc95be7bae5154d62327eb2291409175698afe5'
CANDIDATE_SHA='ad36454272a22ea3d51f819fce757387655708d4276c7efe1cc6bf1be3e0744a'

def read(p):return json.loads(p.read_bytes())
def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def binding(p):return dict(bytes=p.stat().st_size,sha256=file_sha(p))
def match_file(p,expected):
    assert p.is_file() and binding(p)=={k:expected[k] for k in ('bytes','sha256')},str(p)
def state_hash(state):
    h=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(json.dumps(list(a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()

def check_environment(lock):
    v=lock['values']
    actual=dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,
                numpy=np.__version__,pillow=PIL.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    assert all(actual[k]==v[k] for k in actual),actual
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.get_device_name(0)==v['device_name']
    assert list(torch.cuda.get_device_capability(0))==v['device_capability']
    from torchvision.models import mobilenet_v3_large,efficientnet_v2_s
    for fn in [mobilenet_v3_large,efficientnet_v2_s]:
        p=Path(inspect.getsourcefile(inspect.unwrap(fn)));assert file_sha(p)==v['baseline_source_sha256'][p.name]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    actual.update(device=torch.cuda.get_device_name(0),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                  deterministic_algorithms=True,amp=False,tf32=False,precision='FP32')
    return actual

class CanonicalDataset(Dataset):
    def __init__(self,root,rows,phase,seed):
        self.ids=require_phase_rows(rows,phase)
        self.rows=rows;self.path=str(Path(root)/('canonical_uint8_'+phase+'.npy'))
        self.phase=phase;self.seed=seed;self.epoch=0;self.array=None;self.reference=None
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        if self.array is None:
            self.array=np.load(self.path,mmap_mode='r',allow_pickle=False)
            assert self.array.dtype==np.uint8 and self.array.shape==(len(self.rows),224,224,3)
        if self.reference is None:self.reference=load_reference(HERE)
        r=self.rows[i]
        x=cached_tensor(self.array[i],self.reference,r['sha256'],self.seed,self.epoch,self.phase=='train')
        return x,int(r['class_index']),i

def loader(dataset,generator,shuffle,device='cuda'):
    # Kaggle Linux: workers only read CPU cache tensors, never initialize CUDA.
    return DataLoader(dataset,batch_size=32,shuffle=shuffle,num_workers=0,drop_last=False,
                      pin_memory=device=='cuda',persistent_workers=False,generator=generator)

def main_logits(output,name):return output[0] if name in MODES else output

def train_one_epoch(model,data,optimizer,name,expected_count,device='cuda'):
    model.train();order=[];loss_sum=0.;n=0;steps=0;max_gradient_norm=0.
    for x,y,indices_batch in data:
        x=x.to(device,non_blocking=device=='cuda');y=y.to(device,non_blocking=device=='cuda')
        if device=='cpu': x=x.contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        batch=model(x);loss=supervised_loss(batch,y,name)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at batch {steps + 1}, indices={indices_batch.tolist()}')
        loss.backward()
        try:
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        except RuntimeError as exc:
            if 'non-finite' not in str(exc):
                raise
            bad=[key for key,p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            raise FloatingPointError(f'Nonfinite gradient norm at batch {steps + 1}, '
                                     f'indices={indices_batch.tolist()}, tensors={bad[:12]}') from exc
        optimizer.step();steps+=1
        max_gradient_norm=max(max_gradient_norm,float(norm.item()))
        n+=len(y);loss_sum+=float(loss.item())*len(y);order.extend(indices_batch.tolist())
    assert sorted(order)==list(range(expected_count)) and n==expected_count
    return dict(loss=loss_sum/n,order=order,samples=n,steps=steps,max_unclipped_gradient_norm=max_gradient_norm)

def evaluate_validation(model,data,rows,name,output,device='cuda'):
    model.eval();all_logits=[];all_probs=[];truth=[];seen=[];loss_sum=0.
    with torch.inference_mode():
        for x,y,indices in data:
            x=x.to(device,non_blocking=device=='cuda');y_gpu=y.to(device,non_blocking=device=='cuda')
            if device=='cpu': x=x.contiguous(memory_format=torch.channels_last)
            output_batch=model(x);z=main_logits(output_batch,name)
            assert torch.isfinite(z).all()
            loss_sum+=float(supervised_loss(output_batch,y_gpu,name).item())*len(y)
            probabilities=torch.softmax(z,dim=1)
            all_logits.append(z.cpu().numpy());all_probs.append(probabilities.cpu().numpy())
            truth.extend(y.tolist());seen.extend(rows[int(i)]['sha256'] for i in indices)
    require_exact_prediction_order([r['sha256'] for r in rows],seen)
    logits=np.concatenate(all_logits);probs=np.concatenate(all_probs)
    predicted=probs.argmax(axis=1).tolist()
    scores=score_labels(truth,predicted)
    scores['supervised_loss']=loss_sum/len(truth)
    np.savez_compressed(output,logits=logits,probabilities=probs,labels=np.array(truth,dtype=np.int64),
                        sha256=np.array(seen,dtype='U64'),predicted=np.array(predicted,dtype=np.int64))
    return scores

def checkpoint(path,model,optimizer,scheduler,selection,epoch,generator,job,release_sha):
    data=dict(model_state=model.state_dict(),optimizer_state=optimizer.state_dict(),scheduler_state=scheduler.state_dict(),
              epoch=epoch,selection=selection,job=job,release_sha256=release_sha,recipe_sha256=RECIPE_SHA,
              cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),shuffle_rng=generator.get_state())
    temp=path.with_suffix('.writing');torch.save(data,temp);os.replace(temp,path)

def fit(out):
    start=time.monotonic()
    release=read(HERE/'EXPERIMENT_RELEASE.json');job=read(HERE/'FIT_JOB.json')
    assert release['status']=='RELEASED_SCOPED_CONTROLLED_EXPERIMENT'
    assert release['training_allowed'] is True
    assert release['original_n01_audit_status']=='FAIL_PRESERVED'
    assert release['biological_independence_established'] is False
    assert release['expert_labels_validated'] is False
    assert release['untouched_external_test'] is False
    for name,expected in release['source_files'].items():match_file(HERE/name,expected)
    assert file_sha(HERE/'TRAINING_RECIPE.json')==RECIPE_SHA
    assert file_sha(HERE/'CANDIDATE_ASSIGNMENT.json')==CANDIDATE_SHA
    recipe=read(HERE/'TRAINING_RECIPE.json');candidate=read(HERE/'CANDIDATE_ASSIGNMENT.json')
    assert dict(model=job['model'],seed=job['seed']) in recipe['run_order']
    assert job['resume_checkpoint'] is None and job['test_evaluation'] is False
    assert job['release_sha256']==file_sha(HERE/'EXPERIMENT_RELEASE.json')
    assert job['job_id'] in release['allowed_job_ids']
    assert job['max_wall_seconds']>job['save_reserve_seconds']>=120
    env=check_environment(read(HERE/'ENVIRONMENT_LOCK.json'))
    indices=list(Path('/kaggle/input').glob('**/CACHE_INDEX.json'))
    assert len(indices)==1,'Attach exactly one verified n05 cache output'
    cache_root=indices[0].parent
    lock=release['cache_files']
    for name in ['CACHE_INDEX.json','RESULT.json','canonical_uint8_train.npy','canonical_uint8_val.npy']:
        match_file(cache_root/name,lock[name])
    result=read(cache_root/'RESULT.json')
    assert result['status']=='COMPLETE_CANONICAL_CACHE_NOT_TRAINING_RELEASE' and result['images']==8370 and not result['failures']
    index=read(indices[0]);assert index['candidate_sha256']==CANDIDATE_SHA
    assert len(index['rows'])==len(candidate['rows'])==8370
    for a,b in zip(index['rows'],candidate['rows']):
        assert all(a[k]==b[k] for k in ['relative_path','sha256','bytes','label_folder','candidate_group','split'])
        assert a['class_index']==recipe['class_order'].index(a['label_folder'])
    phase_rows={s:[r for r in index['rows'] if r['split']==s] for s in ['train','val']}
    assert len(phase_rows['train'])==5859 and len(phase_rows['val'])==1258
    for s in phase_rows:require_phase_rows(phase_rows[s],s)
    assert not {r['sha256'] for r in phase_rows['train']} & {r['sha256'] for r in phase_rows['val']}
    assert not {r['candidate_group'] for r in phase_rows['train']} & {r['candidate_group'] for r in phase_rows['val']}
    seed=job['seed'];name=job['model'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=new_model(name,seed)
    initial=state_hash(model.state_dict());common=None
    if name in MODES:
        ref=make_model('adaptive_softmax',seed,num_classes=12)
        own=model.state_dict();refstate=ref.state_dict()
        shared=[k for k in own if k in refstate and own[k].shape==refstate[k].shape and not k.startswith(('gate_proj.','fused_head.'))]
        assert shared and all(torch.equal(own[k],refstate[k]) for k in shared)
        common=state_hash({k:own[k] for k in shared});del ref,refstate,own
    save(out/'INITIALIZATION.json',dict(model=name,seed=seed,full_state_sha256=initial,common_state_sha256=common,
                                      fresh_weights=True,parameters=sum(p.numel() for p in model.parameters())))
    model=model.cuda();torch.manual_seed(seed)
    optimizer=make_optimizer(model);scheduler=make_scheduler(optimizer)
    train_gen=torch.Generator().manual_seed(seed)
    val_gen=torch.Generator().manual_seed(seed+1000003)
    train_set=CanonicalDataset(cache_root,phase_rows['train'],'train',seed)
    val_set=CanonicalDataset(cache_root,phase_rows['val'],'val',seed)
    train_loader=loader(train_set,train_gen,True);val_loader=loader(val_set,val_gen,False)
    select=SelectionState(patience=15);history=[];steps=0
    release_sha=file_sha(HERE/'EXPERIMENT_RELEASE.json')
    save(out/'ENVIRONMENT_ACTUAL.json',env)
    save(out/'PHASE_INDEX.json',dict(train=phase_rows['train'],val=phase_rows['val'],test_images_opened=0))
    status='COMPLETED_MAX_EPOCHS'
    for epoch in range(60):
        elapsed=time.monotonic()-start
        estimated=max([h['epoch_seconds'] for h in history],default=0.)
        if elapsed+estimated+job['save_reserve_seconds']>=job['max_wall_seconds']:
            status='PARTIAL_TIME_BUDGET_NOT_COMPLETE';break
        t0=time.monotonic();train_set.epoch=epoch
        lr=float(optimizer.param_groups[0]['lr'])
        trained=train_one_epoch(model,train_loader,optimizer,name,len(train_set));steps+=trained['steps']
        np.save(out/('train_order_epoch%03d.npy'%epoch),np.array(trained['order'],dtype=np.int64),allow_pickle=False)
        validation=evaluate_validation(model,val_loader,phase_rows['val'],name,out/('validation_epoch%03d.npz'%epoch))
        decision=select.observe(epoch,validation['macro_f1'])
        scheduler.step()
        torch.cuda.synchronize()
        record=dict(epoch=epoch,train_loss=trained['loss'],lr=lr,next_lr=float(optimizer.param_groups[0]['lr']),
                    validation=validation,selection=decision,epoch_seconds=time.monotonic()-t0,optimizer_steps=steps,
                    training_samples=trained['samples'],validation_samples=len(val_set),max_unclipped_gradient_norm=trained['max_unclipped_gradient_norm'])
        history.append(record);save(out/'EPOCHS.json',history)
        checkpoint(out/'last.pth',model,optimizer,scheduler,decision['state'],epoch,train_gen,job,release_sha)
        if decision['improved']:
            torch.save(dict(model_state=model.state_dict(),epoch=epoch,validation=validation,job=job,
                            recipe_sha256=RECIPE_SHA,release_sha256=release_sha),out/'best.writing')
            os.replace(out/'best.writing',out/'best.pth')
        save(out/'PROGRESS.json',dict(status='TRAINING',job=job,epoch=epoch,best_epoch=select.best_epoch,
                                    best_validation_macro_f1=select.best_score,elapsed_seconds=time.monotonic()-start))
        print(json.dumps(record),flush=True)
        if decision['stop']:status='COMPLETED_EARLY_STOPPING';break
    final=dict(status=status,job=job,epochs_completed=len(history),optimizer_steps=steps,best_epoch=select.best_epoch,
               best_validation_macro_f1=select.best_score,test_images_opened=0,test_predictions=0,
               elapsed_seconds=time.monotonic()-start,release_sha256=release_sha,recipe_sha256=RECIPE_SHA,
               limitation='Reference-label internal grouped comparison; no biological independence or external accuracy claim')
    save(out/'FIT_RESULT.json',final)
    return final

def main():
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=Path('/kaggle/working')/('LeafFormer_controlled_fit_'+stamp);out.mkdir(exist_ok=False)
    for p in HERE.iterdir():
        if p.is_file():(out/p.name).write_bytes(p.read_bytes())
    failed=False
    try:fit(out)
    except BaseException:
        failed=True;save(out/'FAILURE.json',dict(traceback=traceback.format_exc(),status='FAILED_PRESERVED_NOT_COMPLETE'))
    finally:
        records=[dict(path=p.relative_to(out).as_posix(),**binding(p)) for p in sorted(out.rglob('*')) if p.is_file()]
        save(out/'OUTPUT_MANIFEST.json',dict(files=records))
        package=out.with_suffix('.zip')
        with zipfile.ZipFile(package,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
        print(json.dumps(dict(native_zip=package.name,**binding(package),failed=failed)),flush=True)
    if failed:raise RuntimeError('Fit failed; all available artifacts preserved')

if __name__=='__main__':main()

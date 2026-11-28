# -*- coding: utf-8 -*-
"""Analyze already verified saved numeric arrays; no image/model/checkpoint loads."""
from pathlib import Path
import datetime,hashlib,io,json,sys,zipfile
import numpy as np
W=Path('<LOCAL_WORKSPACE_PATH> Tiến - UIT');R=W/'Q3/tổng hợp làm sạch ngày 15-10';T=R/'25_cham_test_sau_khoa_mo_hinh';E=T/'internal_evaluation_engine_r1';X=T/'internal_evaluation_execution_r1';A=T/'internal_evaluation_amendment_r1';OUT=X/'analysis_r1'
sys.dont_write_bytecode=True;sys.path.insert(0,str(E))
import paired_metrics as pm
def read(p):return json.loads(p.read_bytes())
def enc(o):return (json.dumps(o,ensure_ascii=False,indent=2)+'\n').encode('utf8')
def bind(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def put(p,o):
 with p.open('xb') as f:f.write(enc(o))
checks=[]
def check(name,ok):
 if not ok:raise ValueError(name)
 checks.append(dict(name=name,passed=True))
def utc(v):return datetime.datetime.fromisoformat(v.replace('Z','+00:00'))
protocol=read(T/'r1/TEST_PROTOCOL.json');freeze=read(A/'CHECKPOINT_FREEZE.json');amend=read(A/'AMENDMENT.json')
check('original paired metrics locked',bind(E/'paired_metrics.py')['sha256']=='7b2b8d2820bde06158f115ebcca68ec2e914321d246bda6171d77eeeacdf92ad')
check('actual 18-checkpoint freeze unchanged',bind(A/'CHECKPOINT_FREEZE.json')['sha256']=='22140f8d11df258dd52bf415f07e157518f9711760f056930f3b821e19e58f88')
check('original R2 unchanged',bind(Path(amend['preserved_r2']['path']))==amend['preserved_r2'])
check('historical uncertainty retained',amend['r2_admission_passed'] is False)
indexraw=(X/'base/CACHE_INDEX.json').read_bytes();check('cache index bytes',dict(bytes=len(indexraw),sha256=hashlib.sha256(indexraw).hexdigest())==protocol['inference']['cache_index'])
rows=[r for r in json.loads(indexraw)['rows'] if r['split']=='test'];truth=np.array([r['class_index'] for r in rows],dtype=np.int64);ids=[r['sha256'] for r in rows];groups=[r['candidate_group'] for r in rows]
check('1253 exact singleton groups',len(rows)==len(set(ids))==len(set(groups))==1253)
frozen={r['job_id']:r for r in freeze['checkpoints']+freeze['kd_decision']['checkpoints']};predictions={};per_job=[];evidence={};chronology=[]
for kind,run,receiptname in [('base','358944426','TEST_NATIVE_VERIFICATION_20261016T084417357755Z.json'),('kd','358951174','KD_TEST_NATIVE_VERIFICATION_20261016T090737872418Z.json')]:
 d=X/kind/('run'+run);vp=d/receiptname;v=read(vp);archive=next(d.glob('*.zip'));executed=d/'executed.ipynb';release=read(X/kind/'RELEASE_RECEIPT.json');obs=read(X/kind/'SUBMISSION_OBSERVATION.json')
 check(kind+' native complete',v['complete'] is True and v['verification_errors']==[] and not v['native_job_failures'])
 for key,p in [('native',archive),('executed_notebook',executed)]:check(kind+' actual '+key,all(bind(p)[k]==v[key][k] for k in ('bytes','sha256')))
 sub=X/kind/('REAL_TEST_SUBMISSION.json' if kind=='base' else 'REAL_KD_TEST_SUBMISSION.json');check(kind+' final submission bound',all(bind(sub)[k]==v['submission'][k] for k in ('bytes','sha256')))
 check(kind+' one Save',obs['save_executions']==1 and obs['version']==1)
 rel=read(Path(release['release']['path']));check(kind+' freeze before release before Save',utc(freeze['frozen_utc'])<utc(rel['released_utc'])<utc(obs['save_invoked_utc']))
 chronology.append(dict(kind=kind,run_id=run,frozen_utc=freeze['frozen_utc'],released_utc=rel['released_utc'],save_invoked_utc=obs['save_invoked_utc'],terminal_ui_runtime_seconds=81.1 if kind=='base' else 45.3,save_executions=1))
 verified={r['job_id']:r for r in v['saved_jobs_numerically_verified']}
 with zipfile.ZipFile(archive) as z:
  root=read_native=json.loads(z.read('RESULT.json'));check(kind+' native complete job count',len(root['results'])==(15 if kind=='base' else 3) and not root['failures'])
  for job in root['expected_jobs']:
   check('job unique and frozen '+job,job not in predictions and job in frozen and job in verified)
   raw=z.read(job+'/predictions.npz')
   with np.load(io.BytesIO(raw),allow_pickle=False) as a:pred=a['predicted'].copy();labels=a['labels'];actualids=a['sha256'].tolist();actualgroups=a['groups'].tolist()
   check('exact IDs labels groups '+job,actualids==ids and actualgroups==groups and np.array_equal(labels,truth) and pred.dtype==np.int64 and pred.shape==(1253,))
   result=json.loads(z.read(job+'/RESULT.json'));score=pm.scores(truth,pred)
   check('unchanged saved scores '+job,all(np.allclose(np.asarray(score[k]),np.asarray(result['scores'][k]),rtol=0,atol=1e-12) for k in score))
   fr=frozen[job];predictions[job]=pred
   per_job.append(dict(job_id=job,seed=fr['seed'],model=job.rsplit('_seed',1)[0],training_run_id=fr['run_id'],selected_epoch_zero_based=fr['epoch'],checkpoint=fr['checkpoint'],evaluation_run_id=run,prediction_member=job+'/predictions.npz',prediction_binding=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),scores=score))
 evidence[kind]=dict(native=bind(archive),executed_notebook=bind(executed),verification=bind(vp),submission=bind(sub),release=release['release'],preflight=bind(X/kind/'PREFLIGHT.json'),native_checks=len(v['checks']))
check('all18 retained exactly',set(predictions)==set(frozen) and len(predictions)==18)
models=['adaptive_softmax','fixed_equal_average','concatenation','mobilenet_v3_large','efficientnet_v2_s','adaptive_kd'];seeds=protocol['seeds'];summaries=[]
for model in models:
 jobs=[next(x for x in per_job if x['job_id']==model+'_seed'+str(s)) for s in seeds]
 summary=dict(model=model,seed_order=seeds,per_seed=[dict(seed=x['seed'],accuracy=x['scores']['accuracy'],macro_f1=x['scores']['macro_f1']) for x in jobs])
 for metric in ['accuracy','macro_f1']:
  vals=np.array([x['scores'][metric] for x in jobs]);summary[metric]=dict(mean=float(vals.mean()),sample_sd=float(vals.std(ddof=1)))
 summaries.append(summary)
intervals=[];cfg=protocol['metrics']['paired_interval']
for left,right,priority in [('adaptive_softmax','fixed_equal_average','PRIMARY'),('adaptive_softmax','concatenation','PRIMARY'),('adaptive_kd','adaptive_softmax','SECONDARY_PRESPECIFIED_KD')]:
 a=np.array([predictions[left+'_seed'+str(s)] for s in seeds]);b=np.array([predictions[right+'_seed'+str(s)] for s in seeds])
 result=pm.paired_group_interval(truth,a,b,groups,repetitions=cfg['repetitions'],bootstrap_seed=cfg['seed']);intervals.append(dict(left_model=left,right_model=right,priority=priority,**result))
check('same paired resampling draws in all contrasts',len({r['sample_index_sha256'] for r in intervals})==1)
result=dict(status='COMPLETE_INTERNAL_DESCRIPTIVE_EVALUATION_ALL18',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Approved separate internal descriptive evaluation with disclosed unknown historical exposure; not R2 admission or untouched/external validation.',samples=1253,models=6,checkpoint_count=18,seed_order=seeds,class_order=protocol['class_order'],summaries=summaries,per_job=per_job,paired_contrasts=intervals,chronology=chronology,evidence=evidence,amendment=bind(A/'AMENDMENT.json'),freeze=bind(A/'CHECKPOINT_FREEZE.json'),protocol=bind(T/'r1/TEST_PROTOCOL.json'),analysis_source=bind(Path(__file__)),paired_metrics_source=bind(E/'paired_metrics.py'),numpy_version=np.__version__,checks=checks,checks_passed=len(checks),training_allowed=False,further_test_submission_allowed=False,test_based_changes_allowed=False,r2_admission_passed=False,test_predictions_before_freeze=None,unknown_account_wide_count=None,known_n05_preprocessing=dict(test_images=1253,total_images=8370),known_legacy_test_run_ids=['354837156','354358841'],original_audit='FAIL_PRESERVED',biological_independence_established=False,expert_labels_validated=False,all_outcomes_retained=True,local_model_execution=False,local_checkpoint_deserialization=False,local_image_processing=False,limitations=['Historical exposure is unknown beyond documented evidence; no claim of never-seen or untouched data.','All1253 recorded test groups are singletons; resampling does not establish physical-leaf/tree independence.','Reference labels have not been validated by experts.','Three fixed seeds and conditional descriptive intervals do not establish population generalization or significance.','MobileNet seed123 early stopping and low result retained; no model/seed/image filtering.'],local_verification_repairs=dict(submission_locator_correction=str(X/'kd/development_submission_binding_01/CORRECTION.json'),metadata_reference_revision=bind(T/'internal_evaluation_native_verifier_r2/PREPARATION_RECEIPT.json'),exact_integral_count_revision=bind(T/'internal_evaluation_native_verifier_r3/PREPARATION_RECEIPT.json'),failed_receipts=[bind(p) for p in sorted((X/'kd/run358951174').glob('KD_TEST_NATIVE_VERIFICATION_*.json')) if not read(p)['complete']],gpu_reruns=0))
OUT.mkdir(exist_ok=False);put(OUT/'INTERNAL_EVALUATION18.json',result)
lines=['LEAFFORMER - ĐÁNH GIÁ NỘI BỘ 18 CHECKPOINT','Ngày UTC: '+result['created_utc'],'Đủ 18 checkpoint / 6 cấu hình / seeds42,123,2026 / 1253 ảnh.','Phạm vi: mô tả nội bộ, công khai giới hạn lịch sử; R2 không được coi là đạt.','Freeze18 trước cả hai lần Save; n31=81.1s, n32=45.3s, mỗi lượt Save1.','','Accuracy và Macro-F1: mean ± sample SD qua 3 seed (đơn vị điểm phần trăm).']
for s in summaries:lines.append(s['model']+': accuracy %.4f ± %.4f; macro-F1 %.4f ± %.4f'%(100*s['accuracy']['mean'],100*s['accuracy']['sample_sd'],100*s['macro_f1']['mean'],100*s['macro_f1']['sample_sd']))
lines+=['','Đối chiếu ghép cặp Macro-F1: mean delta và khoảng mô tả95%, 2000 lần PCG64 seed20261015 (điểm phần trăm).']
for c in intervals:lines.append('%s - %s [%s]: %.4f; [%.4f, %.4f]'%(c['left_model'],c['right_model'],c['priority'],100*c['mean_delta'],100*c['interval'][0],100*c['interval'][1]))
lines+=['','Giữ nguyên cả kết quả thấp và mọi hồ sơ lỗi. Các lỗi verifier local được lưu riêng; không chạy lại n32.','Không suy ra ý nghĩa thống kê, tính độc lập lá/cây, nhãn chuyên gia hoặc dữ liệu chưa từng được xem.','n05 đã decode/cache1253 test; legacytest đã có. Tổng lịch sử toàn tài khoản vẫn unknown/null.','Không thay recipe/model/seed/checkpoint/ảnh theo kết quả này. Bản thảo chưa chỉnh sửa.']
with (OUT/'KET_QUA_NOI_BO.txt').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
put(OUT/'ANALYSIS_RECEIPT.json',dict(created_utc=result['created_utc'],output=bind(OUT/'INTERNAL_EVALUATION18.json'),summary=bind(OUT/'KET_QUA_NOI_BO.txt'),checks_passed=len(checks),original_R2_unchanged=bind(Path(amend['preserved_r2']['path']))==amend['preserved_r2'],no_retraining=True))
print(json.dumps(dict(status=result['status'],checks=len(checks),summaries=summaries,paired=[{k:x[k] for k in ['left_model','right_model','mean_delta','interval']} for x in intervals]),ensure_ascii=False))

"""Pure metadata and arithmetic rules; safe to verify without model execution."""
import math
from dataclasses import dataclass, asdict

def score_labels(truth, predicted, classes=12):
    if len(truth)!=len(predicted) or not truth: raise ValueError('Prediction coverage mismatch or empty')
    cm=[[0]*classes for _ in range(classes)]
    for y,p in zip(truth,predicted):
        if type(y) is not int or type(p) is not int or not 0<=y<classes or not 0<=p<classes:
            raise ValueError('Class index out of bounds')
        cm[y][p]+=1
    f1=[];recall=[];precision=[];support=[]
    for c in range(classes):
        tp=cm[c][c];n=sum(cm[c]);called=sum(row[c] for row in cm)
        support.append(n);recall.append(tp/n if n else 0.);precision.append(tp/called if called else 0.)
        f1.append(2*tp/(n+called) if n+called else 0.)
    return dict(n=len(truth),accuracy=sum(cm[c][c] for c in range(classes))/len(truth),
                macro_f1=sum(f1)/classes,per_class_f1=f1,precision=precision,recall=recall,support=support,confusion=cm)

def require_phase_rows(rows,phase):
    if phase not in ('train','val'):raise ValueError('Training runner cannot open test data')
    if not rows or any(r['split']!=phase for r in rows):raise ValueError('Mixed or empty phase')
    ids=[r['sha256'] for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate IDs in phase')
    if [r['cache_row'] for r in rows]!=list(range(len(rows))):raise ValueError('Cache row order differs')
    if any(r['cache_file']!='canonical_uint8_'+phase+'.npy' for r in rows):raise ValueError('Unexpected cache filename')
    return ids

def require_exact_prediction_order(expected,seen):
    if expected!=seen:raise ValueError('Missing, repeated or reordered validation prediction IDs')

@dataclass
class SelectionState:
    patience:int=15
    best_score:float=None
    best_epoch:int=None
    last_epoch:int=-1
    non_improving:int=0
    def observe(self,epoch,score):
        if epoch!=self.last_epoch+1:raise ValueError('Epoch sequence broken')
        if not math.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid validation score')
        improved=self.best_score is None or score>self.best_score
        self.last_epoch=epoch
        if improved:self.best_score=score;self.best_epoch=epoch;self.non_improving=0
        else:self.non_improving+=1
        return dict(improved=improved,stop=self.non_improving>=self.patience,state=asdict(self))

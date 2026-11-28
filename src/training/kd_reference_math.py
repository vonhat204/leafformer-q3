"""Pure arithmetic reference for KD; no images, tensors, model or checkpoint loading."""
import math

def _log_softmax(values, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    if len(values) != 12 or any(not math.isfinite(float(v)) for v in values):
        raise ValueError('expected 12 finite class logits')
    scaled=[float(v)/temperature for v in values]
    largest=max(scaled)
    normalizer=math.log(sum(math.exp(v-largest) for v in scaled))
    return [v-largest-normalizer for v in scaled]

def kd_term(student, teacher, temperature=4.0):
    if not student or len(student)!=len(teacher):
        raise ValueError('nonempty matched batches required')
    loss=0.0
    for zs,zt in zip(student,teacher):
        ls=_log_softmax(zs,temperature);lt=_log_softmax(zt,temperature)
        loss+=sum(math.exp(t)*(t-s) for s,t in zip(ls,lt))
    return temperature**2*loss/len(student)

def student_gradient(student, teacher, temperature=4.0, coefficient=0.45):
    if not math.isfinite(coefficient) or coefficient<0:
        raise ValueError('invalid coefficient')
    kd_term(student,teacher,temperature)  # validate shape and finite inputs
    n=len(student)
    return [[coefficient*temperature/n*(math.exp(s)-math.exp(t))
             for s,t in zip(_log_softmax(zs,temperature),_log_softmax(zt,temperature))]
            for zs,zt in zip(student,teacher)]

def combined(supervised, student, teacher, temperature=4.0, coefficient=0.45):
    if not math.isfinite(supervised) or not math.isfinite(coefficient) or coefficient<0:
        raise ValueError('invalid loss or coefficient')
    if coefficient==0:
        return supervised
    return supervised+coefficient*kd_term(student,teacher,temperature)

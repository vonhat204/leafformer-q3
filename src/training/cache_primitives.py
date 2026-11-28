"""Kaggle-only canonical cache functions; no classifier or checkpoint loading."""
from pathlib import Path
# Locally scoped branch ablation uses this module's helpers.
import ast
import hashlib
import numpy as np
from PIL import Image, ImageOps

def load_reference(source_dir):
    # Execute only the exact original preprocessing definitions, not the model module.
    import torch
    namespace = dict(Image=Image, ImageOps=ImageOps, np=np, torch=torch, hashlib=hashlib)
    for filename, names in [('leafformer_locked_architecture.py', ['LetterboxResize']),
                            ('controlled_training_components.py', ['augmentation_plan', 'prepare_image'])]:
        tree = ast.parse((Path(source_dir)/filename).read_bytes())
        nodes = [x for x in tree.body if isinstance(x, (ast.ClassDef, ast.FunctionDef)) and x.name in names]
        assert [x.name for x in nodes] == names
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), namespace)
    return namespace

def canonical_uint8(image, reference):
    out = reference['LetterboxResize'](224, 0)(ImageOps.exif_transpose(image).convert('RGB'))
    return np.asarray(out, dtype=np.uint8).copy()

def transform_uint8(a, plan):
    if plan['hflip']: a = np.flip(a, axis=1)
    if plan['vflip']: a = np.flip(a, axis=0)
    if plan['quarter_turns']: a = np.rot90(a, plan['quarter_turns'], axes=(0, 1))
    return np.ascontiguousarray(a)

def normalize_uint8(a):
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8
    x = a.astype(np.float32)/np.float32(255.)
    x = (x-np.array([.485, .456, .406], dtype=np.float32))/np.array([.229, .224, .225], dtype=np.float32)
    return x.transpose(2, 0, 1).copy()

def cached_tensor(a, reference, sha256, seed=42, epoch=0, training=False):
    import torch
    if training: a = transform_uint8(a, reference['augmentation_plan'](sha256, seed, epoch))
    return torch.from_numpy(normalize_uint8(a))

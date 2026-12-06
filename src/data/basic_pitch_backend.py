"""Optional pretrained Basic Pitch labeler, isolated from the scratch-trained music generator."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('NUMBA_CACHE_DIR',str(ROOT/'data/cache/numba'))
sys.path.insert(0,str(ROOT/'.deps/basic_pitch'))

import numpy as np
import onnxruntime as ort
from basic_pitch.inference import Model,predict

MODEL_PATH=ROOT/'.deps/basic_pitch/basic_pitch/saved_models/icassp_2022/nmp.onnx'


def load_labeler():
    labeler=Model(MODEL_PATH)
    if labeler.model_type!=Model.MODEL_TYPES.ONNX:
        raise ValueError('this experiment requires the packaged ONNX labeler')
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    options.inter_op_num_threads=1
    labeler.model=ort.InferenceSession(str(MODEL_PATH),sess_options=options,providers=['CPUExecutionProvider'])
    return labeler


def transcribe(path,labeler,duration):
    arrays,midi,raw=predict(path,model_or_model_path=labeler,onset_threshold=.5,frame_threshold=.3,
                            minimum_note_length=127.70,multiple_pitch_bends=False,melodia_trick=True)
    events=[]
    for start,end,pitch,activation,_ in sorted(raw,key=lambda n:(n[0],n[2],n[1])):
        first,last=max(0.,float(start)),min(duration,float(end))
        if last<=first:
            continue
        if not (0<=int(pitch)<=127 and np.isfinite([first,last,activation]).all()):
            raise ValueError('invalid transcribed note')
        events.append(dict(start=first,end=last,midi=int(pitch),activation_mean=float(activation),
                           human_verified=False))
    return events,arrays,midi


def coverage(events,duration):
    total,cursor=0.,0.
    for event in sorted(events,key=lambda e:e['start']):
        first,last=max(0.,event['start']),min(duration,event['end'])
        total+=max(0.,last-max(cursor,first))
        cursor=max(cursor,last)
    return total/duration


def provenance():
    return dict(labeler='Spotify Basic Pitch',pretrained_labeler=True,generator_weights_modified=False,
                basic_pitch_version=importlib.metadata.version('basic-pitch'),onnxruntime_version=ort.__version__,
                model_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
                model_path=str(MODEL_PATH),runtime='CPUExecutionProvider',onset_threshold=.5,
                frame_threshold=.3,minimum_note_length_ms=127.70,melodia_trick=True,
                basic_pitch_inference_sha256=hashlib.sha256((MODEL_PATH.parents[2]/'inference.py').read_bytes()).hexdigest())

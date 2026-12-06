"""Known predicted notes as aligned conditioning; absence of a label is not a verified rest."""
import numpy as np


def note_activity_arrays(events,frames,frame_rate):
    active=np.zeros((frames,88),dtype=np.uint8)
    onset=np.zeros_like(active)
    for e in events:
        pitch=int(e['midi'])-21
        if not 0<=pitch<88:
            raise ValueError('note outside the Basic Pitch piano-key vocabulary')
        if not np.isfinite([e['start'],e['end']]).all() or e['end']<=e['start']:
            raise ValueError('invalid note time interval')
        first=max(0,int(np.floor(e['start']*frame_rate+1e-8)))
        last=min(frames,int(np.ceil(e['end']*frame_rate-1e-8)))
        if last>first and first<frames:
            active[first:last,pitch]=1
            onset[first,pitch]=1
    return dict(active=active,onset=onset,predicted_note_present=active.any(axis=1))

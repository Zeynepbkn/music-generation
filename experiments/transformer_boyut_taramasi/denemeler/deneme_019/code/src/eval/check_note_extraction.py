"""Check note identity, timing, uncertainty handling and real pYIN on a known melody."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.note_extraction import extract, events_from_pitch, synthesize, note_name
import numpy as np


def main():
    f0 = np.r_[np.full(100, 440.), np.full(100, 523.2511), np.full(100, np.nan)]
    voiced = np.isfinite(f0)
    probability = voiced.astype(float)
    events, _ = events_from_pitch(f0, voiced, probability, 3., hop=1, rate=100)
    assert [e['midi'] for e in events] == [69, 72]
    assert events[0]['start'] == 0 and abs(events[0]['end']-1.) < .01
    assert not events_from_pitch(f0, voiced, probability*.2, 3., hop=1, rate=100)[0]
    assert note_name(60) == 'C4' and note_name(69) == 'A4'
    target = [dict(start=.3, end=1.2, midi=69), dict(start=1.6, end=2.5, midi=72)]
    wave = synthesize(target, 3*22050, 22050)
    measured, pitch = extract(wave, 22050)
    pitches = {e['midi'] for e in measured}
    assert pitches == {69, 72}, measured
    for expected in target:
        found = max((e for e in measured if e['midi']==expected['midi']), key=lambda e:e['end']-e['start'])
        assert abs(found['start']-expected['start']) < .15
        assert abs(found['end']-expected['end']) < .15
    assert np.isfinite(wave).all() and np.max(np.abs(wave)) < 1
    print('PASS: known notes, silence, uncertain-frame rejection, synthesis and actual pYIN timing', flush=True)


if __name__ == '__main__':
    main()

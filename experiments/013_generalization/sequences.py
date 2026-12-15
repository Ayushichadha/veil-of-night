"""Read local pinned dataset wheels as archives. No network or package import."""
import csv
import hashlib
import io
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(os.environ.get("VEIL_DATA", "data"))
WHEELS = {
    'music21': ('10.5.2', 'dba8696eafab709a244b6f18c64399edcccf4e96ddd1e0e4de7eff0a291c2dec'),
    'cmudict': ('1.1.3', 'e4d421341bf9fa774bcded8e7d6c5d73a1bf8f88edbe129207713850abac4995'),
    'vega_datasets': ('0.9.0', '3d7c63917be6ca9b154b565f4779a31fedce57b01b5b9d99d8a34a7608062a1d'),
}
DATASETS = ('bach','phones','seattle','sf')


def archive(name):
    version, digest = WHEELS[name]
    path = ROOT / f'{name}-{version}-py3-none-any.whl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return ZipFile(path)


def holdout(key):
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % 5 == 0


def pitch_streams():
    split = [[],[]]
    notes = dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)
    with archive('music21') as scores:
        for path in sorted(scores.namelist()):
            if not path.startswith('music21/corpus/bach/') or not path.endswith('.mxl'):
                continue
            with ZipFile(io.BytesIO(scores.read(path))) as mx:
                name = next(k for k in mx.namelist() if k.endswith(('.xml','.musicxml'))
                            and not k.startswith('META-INF/'))
                part = ET.fromstring(mx.read(name)).find('part')
                pitches = []
                for note in part.iter('note'):
                    if any(note.find(tag) is not None for tag in ('rest','grace','chord')):
                        continue
                    if any(t.attrib.get('type')=='stop' for t in note.findall('tie')):
                        continue
                    p = note.find('pitch')
                    if p is not None:
                        pitches.append((notes[p.findtext('step')]+int(float(p.findtext('alter','0'))))%12)
                if len(pitches)>=2:
                    key = bytes((v-pitches[0])%12 for v in pitches)
                    split[holdout(key)].append(np.array(pitches))
    return 12,*split


def phone_streams():
    split = [[],[]]
    with archive('cmudict') as z:
        types = dict(line.split() for line in z.read('cmudict/data/cmudict.phones').decode().splitlines())
        classes = dict(stop=2,fricative=3,affricate=3,aspirate=3,nasal=4,liquid=5,semivowel=5)
        def category(p):
            kind = types[p.rstrip('012')]
            return int(p.endswith('0')) if kind=='vowel' else classes[kind]
        seen = set()
        for line in z.read('cmudict/data/cmudict.dict').decode().splitlines():
            w,*tokens = line.split('#')[0].split()
            w = re.sub(r'\(\d+\)$','',w)
            if w in seen:
                continue
            seen.add(w)
            if len(tokens)>=2:
                split[holdout(w.encode())].append(np.array([category(p) for p in tokens]))
    return 6,*split


def temp_streams(city):
    with archive('vega_datasets') as z:
        text = z.read('vega_datasets/_data/'+city+'-temps.csv').decode()
    rows = [(datetime.strptime(r['date'][:16],'%Y/%m/%d %H:%M'),float(r['temp']))
            for r in csv.DictReader(io.StringIO(text)) if r['temp']]
    end = len(rows)*4//5
    limits = np.quantile([v for _,v in rows[:end]],np.arange(1,6)/6)
    def chunks(seq):
        jumps = [i for i in range(1,len(seq)) if (seq[i][0]-seq[i-1][0]).total_seconds()!=3600]
        return np.split(np.digitize([v for _,v in seq],limits),jumps)
    return 6,chunks(rows[:end]),chunks(rows[end:])


def get(name):
    if name=='bach':
        return pitch_streams()
    if name=='phones':
        return phone_streams()
    assert name in DATASETS
    return temp_streams(name)


def pairs(streams,n,lag):
    x = np.concatenate([a[:-lag] for a in streams])
    y = np.concatenate([a[lag:] for a in streams])
    return np.bincount(x*n+y,minlength=n*n).reshape(n,n)


def triples(streams,n):
    data = np.column_stack([np.concatenate([a[j:j+max(0,len(a)-2)] for a in streams])
                             for j in range(3)])
    return [data[data[:,0]==i,1:] for i in range(n)]


if __name__=='__main__':
    for key in DATASETS:
        n,tr,te = get(key)
        print(key,len(tr),len(te),[len(x) for x in triples(tr,n)],pairs(te,n,1).sum())

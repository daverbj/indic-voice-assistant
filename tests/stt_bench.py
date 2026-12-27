"""Word and character error of speech models on real Bengali recordings (FLEURS test set)."""
import csv,re,sys,time,unicodedata,glob,os,wave
from pathlib import Path
import numpy as np
import subprocess
from faster_whisper import WhisperModel
def decode_audio(f): return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",f,"-ac","1","-ar","16000","-f","s16le","-"],capture_output=True,check=True).stdout,np.int16).astype(np.float32)/32768
R=Path(os.environ.get("VOICE_HOME", "/workspace/voice"));path=sys.argv[1];N=100
def norm(t):
    t=unicodedata.normalize("NFC",t).replace("\u200c","").replace("\u200d","");return re.sub(r"\s+"," ","".join(" " if unicodedata.category(c)[0] in "PS" else c for c in t)).strip().lower()
def dist(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
files={os.path.basename(f):f for f in glob.glob(str(R/"data/fleurs_bn/**/*.wav"),recursive=True)}
rows=[r for r in csv.reader(open(R/"data/fleurs_dl/data/bn_in/test.tsv"),delimiter="\t",quoting=csv.QUOTE_NONE) if r[1] in files]
rows=rows[::max(1,len(rows)//N)][:N]
m=WhisperModel(path,device="cuda",compute_type="float16");w=W=c=C=0;ts=[];ex=[]
for r in rows:
    a=decode_audio(files[r[1]]);t=time.perf_counter()
    h=" ".join(s.text.strip() for s in m.transcribe(a,language="bn",beam_size=1,without_timestamps=True,temperature=0.0,condition_on_previous_text=False)[0]);ts.append((time.perf_counter()-t)/(len(a)/16000))
    x,y=norm(r[2]),norm(h);w+=dist(x.split(),y.split());W+=len(x.split());c+=dist(x,y);C+=len(x);ex.append((r[2],h))
print(f"{os.path.basename(path):52s} WER {100*w/W:.1f}%  CER {100*c/C:.1f}%  {1000*np.median(ts):.0f} ms per second of audio")
for e in ex[:2]: print("   ref:",e[0][:110],"\n   got:",e[1][:110])
q=R/"tests/q_bn_order.wav"
for f in ("q_bn_order","q_bn_tip"): print("  ",f,"|"," ".join(s.text for s in m.transcribe(decode_audio(str(R/f"tests/{f}.wav")),language="bn",beam_size=1,without_timestamps=True,temperature=0.0)[0]))

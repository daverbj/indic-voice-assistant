"""Real Bengali speakers (SLR53) mixed with street sounds (ESC-50) or other people talking."""
import numpy as np,csv,glob,os,subprocess,collections
from concurrent.futures import ThreadPoolExecutor
import onnxruntime as ort, kaldi_native_fbank as knf
R=os.environ.get("VOICE_HOME", "/workspace/voice");rng=np.random.default_rng(3)
F={os.path.basename(f)[:-5]:f for f in glob.glob(R+"/data/slr53/x/**/*.flac",recursive=True)}
by=collections.defaultdict(list)
for u,s,t in csv.reader(open(R+"/data/slr53/utt_spk_text.tsv"),delimiter="\t",quoting=csv.QUOTE_NONE):
    if u in F: by[s].append((u,t))
print("files",len(F),"speakers",len(by),"with>=7",sum(len(v)>=7 for v in by.values()))
spk=sorted(s for s in by if len(by[s])>=7);rng.shuffle(spk);spk=spk[:80]
def load(f):
    return np.frombuffer(subprocess.run(["ffmpeg","-nostdin","-v","error","-i",f,"-ac","1","-ar","16000","-f","s16le","-"],capture_output=True).stdout,np.int16).astype(np.float32)/32768
def trim(a):
    l=np.flatnonzero(np.abs(a)>.03*max(np.abs(a).max(),1e-6)*3);return a[l[0]:l[-1]] if len(l) else a
A={}
with ThreadPoolExecutor(16) as ex:
    keys=[(s,u) for s in spk for u,_ in by[s][:7]]
    for k,a in zip(keys,ex.map(lambda k:trim(load(F[k[1]])),keys)): A[k]=a
esc=[r for r in csv.DictReader(open(R+"/data/esc50/ESC-50-master/meta/esc50.csv"))]
street=[r["filename"] for r in esc if r["category"] in("car_horn","engine","train","siren","footsteps","vacuum_cleaner","rain","wind","airplane","crow","dog","door_wood_knock","helicopter")]
N=[load(R+"/data/esc50/ESC-50-master/audio/"+f) for f in rng.choice(street,60,replace=False)]
def mix(a,snr,kind,me):
    if kind=="street": n=N[rng.integers(len(N))]
    else:
        n=np.zeros(len(a),np.float32)
        for _ in range(3):
            k=keys[rng.integers(len(keys))]
            while k[0]==me: k=keys[rng.integers(len(keys))]
            n+=np.resize(A[k],len(a))/3
    n=np.resize(n,len(a));return a+n*np.sqrt((a**2).mean()/max((n**2).mean(),1e-9)/10**(snr/10))
class S:
    def __init__(s,p,cuda=False):
        o=ort.SessionOptions();o.intra_op_num_threads=4;s.m=ort.InferenceSession(p,o,providers=["CPUExecutionProvider"]);s.i=s.m.get_inputs()[0].name
    def __call__(s,a):
        op=knf.FbankOptions();op.frame_opts.dither=0;op.frame_opts.window_type="hamming";op.mel_opts.num_bins=80;op.frame_opts.samp_freq=16000
        f=knf.OnlineFbank(op);f.accept_waveform(16000,(a*32768).tolist());f.input_finished()
        x=np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32);x-=x.mean(0)
        e=s.m.run(None,{s.i:x[None]})[0][0];return e/np.linalg.norm(e)

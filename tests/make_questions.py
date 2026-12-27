"""Synthesise test questions, then transcribe them. Synthetic speech is easier than real callers."""
import json,urllib.request as u,wave,time
import numpy as np
Q={"bn_order":("bn","আমার অর্ডার নম্বর এক হাজার এক। অর্ডারটা কোথায় আছে?"),"bn_tip":("bn","বৃষ্টির দিনে বাড়িতে কী রান্না করা যায়?"),
"hi_time":("hi","अभी कितने बजे हैं?"),"hi_tip":("hi","मुझे रात को नींद नहीं आती, क्या करूँ?"),"en_order":("en","Can you check order number one zero zero two for me?")}
for k,(l,t) in Q.items():
    b=u.urlopen(u.Request("http://127.0.0.1:18002/v1/audio/speech",json.dumps(dict(model="maya3",input=t,language=l,voice="Siddhant",response_format="pcm")).encode(),{"Content-Type":"application/json"}),timeout=30).read()
    w=wave.open(f"q_{k}.wav","wb");w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(b);w.close()
    a=np.frombuffer(b,np.int16).astype(float);p=np.interp(np.arange(int(len(a)*2/3))*1.5,np.arange(len(a)),a).astype(np.int16).tobytes()
    for lang in (l,"auto"):
        r=json.load(u.urlopen(u.Request(f"http://127.0.0.1:18003/transcribe?language={lang}",p,{"Content-Type":"application/octet-stream"}),timeout=30))
        print(k,lang,r["language"],f'{r["ms"]}ms',"|",r["text"])
    print("   said:",t)

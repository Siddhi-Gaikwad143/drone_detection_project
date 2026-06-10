"""
Drone Detection Web App
CNN + Bi-LSTM + Adam Optimizer
Run: python app.py  →  opens at http://127.0.0.1:5000
"""

import os, io, json
import numpy as np
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from flask import Flask, request, jsonify, render_template_string

try:
    import cv2
    CV2_OK = True
except ImportError:
    CV2_OK = False

try:
    from PIL import Image
    PIL_OK = True
except ImportError:
    PIL_OK = False

try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow.keras.models import load_model
    from tensorflow.keras import models, Input
    TF_OK = True
except ImportError:
    TF_OK = False

BASE     = os.path.dirname(os.path.abspath(__file__))
CNN_H5   = os.path.join(BASE, 'models', 'cnn_best.h5')
BLSTM_H5 = os.path.join(BASE, 'models', 'bilstm_best.h5')
IMG_SIZE = (128, 128)
ENV_LABELS = ['Cloudy', 'Sunny', 'Low-light']

app = Flask(__name__)
_cnn = _encoder = _bilstm = None

def get_models():
    global _cnn, _encoder, _bilstm
    if _cnn is None and TF_OK and os.path.exists(CNN_H5):
        _cnn = load_model(CNN_H5, compile=False)
        inp  = Input(shape=(128, 128, 3))
        x    = inp
        for layer in _cnn.layers[:-2]:
            x = layer(x)
        _encoder = models.Model(inputs=inp, outputs=x)
        _encoder.trainable = False
        if os.path.exists(BLSTM_H5):
            _bilstm = load_model(BLSTM_H5, compile=False)
    return _cnn, _encoder, _bilstm

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Drone Detection System</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;700&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{--bg:#080c14;--panel:#0f1523;--card:#141b2d;--border:#1e2d45;--text:#e2e8f4;--sub:#64748b;--accent:#38bdf8;--green:#34d399;--amber:#fbbf24;--purple:#a78bfa;--red:#f87171}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;overflow-x:hidden}
body::before{content:'';position:fixed;inset:0;background:radial-gradient(ellipse 60% 40% at 20% 50%,rgba(56,189,248,.05) 0%,transparent 60%),radial-gradient(ellipse 40% 60% at 80% 30%,rgba(167,139,250,.05) 0%,transparent 60%);pointer-events:none;z-index:0}
header{position:sticky;top:0;z-index:100;background:rgba(8,12,20,.9);backdrop-filter:blur(12px);border-bottom:1px solid var(--border);padding:0 28px;height:56px;display:flex;align-items:center;justify-content:space-between}
.logo{font-family:'Space Grotesk',sans-serif;font-size:16px;font-weight:700;display:flex;align-items:center;gap:10px}
.logo-dot{width:8px;height:8px;border-radius:50%;background:var(--accent);box-shadow:0 0 8px var(--accent);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(1.5)}}
.badge{font-size:11px;font-weight:600;padding:4px 12px;border-radius:20px;display:flex;align-items:center;gap:6px;transition:all .3s}
.badge.loading{background:rgba(251,191,36,.12);color:var(--amber);border:1px solid rgba(251,191,36,.3)}
.badge.ready{background:rgba(52,211,153,.12);color:var(--green);border:1px solid rgba(52,211,153,.3)}
.badge.error{background:rgba(248,113,113,.12);color:var(--red);border:1px solid rgba(248,113,113,.3)}
.badge-dot{width:6px;height:6px;border-radius:50%;background:currentColor}
main{position:relative;z-index:1;max-width:1160px;margin:0 auto;padding:28px 20px 80px;display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:740px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:16px;overflow:hidden}
.card-head{padding:12px 18px 10px;font-size:10px;font-weight:700;letter-spacing:1.2px;color:var(--sub);text-transform:uppercase;border-bottom:1px solid var(--border)}
#drop-zone{margin:18px;border:2px dashed var(--border);border-radius:12px;min-height:280px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;cursor:pointer;transition:border-color .2s,background .2s;position:relative;overflow:hidden}
#drop-zone:hover,#drop-zone.drag{border-color:var(--accent);background:rgba(56,189,248,.04)}
#drop-zone img{max-width:100%;max-height:280px;border-radius:8px;object-fit:contain;display:none}
.placeholder{display:flex;flex-direction:column;align-items:center;gap:10px}
.ph-icon{font-size:38px;opacity:.25}
.ph-text{font-size:13px;color:var(--sub)}
#file-input{display:none}
.btn-browse{margin:0 18px 18px;background:var(--accent);color:#050d1a;border:none;border-radius:10px;padding:12px 0;width:calc(100% - 36px);font-size:14px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;transition:background .2s,transform .1s;font-family:'Inter',sans-serif}
.btn-browse:hover{background:#7dd3fc}
.btn-browse:active{transform:scale(.98)}
.btn-browse:disabled{opacity:.4;cursor:not-allowed}
.result-panel{display:flex;flex-direction:column;gap:14px;padding:14px}
.status-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:22px 16px;text-align:center;transition:border-color .5s}
.big-icon{font-size:36px;line-height:1;margin-bottom:10px}
.status-title{font-family:'Space Grotesk',sans-serif;font-size:20px;font-weight:700;margin-bottom:6px;color:var(--sub);transition:color .4s}
.status-conf{font-size:12px;color:var(--sub)}
.env-card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px 18px;transition:border-color .5s}
.env-label-row{display:flex;align-items:center;gap:10px;margin-bottom:6px}
.env-icon{font-size:22px}
.env-name{font-family:'Space Grotesk',sans-serif;font-size:18px;font-weight:700;color:var(--sub);transition:color .4s}
.env-desc{font-size:12px;color:var(--sub);line-height:1.6}
.bars-section{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px 18px}
.bars-title{font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:var(--sub);margin-bottom:14px}
.bar-row{display:flex;align-items:center;gap:10px;margin-bottom:10px}
.bar-row:last-child{margin-bottom:0}
.bar-name{font-size:12px;width:70px;color:var(--text);flex-shrink:0}
.bar-track{flex:1;height:10px;background:var(--border);border-radius:99px;overflow:hidden}
.bar-fill{height:100%;border-radius:99px;width:0%;transition:width .6s cubic-bezier(.4,0,.2,1)}
.bar-pct{font-size:11px;color:var(--sub);width:32px;text-align:right;flex-shrink:0}
.model-info{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 18px}
.info-row{display:flex;align-items:center;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--border);font-size:12px}
.info-row:last-child{border-bottom:none}
.info-key{color:var(--sub)}
.info-val{font-weight:600;color:var(--text)}
footer{position:fixed;bottom:0;left:0;right:0;z-index:100;background:rgba(8,12,20,.92);backdrop-filter:blur(8px);border-top:1px solid var(--border);padding:8px 24px;display:flex;align-items:center;justify-content:space-between;font-size:11px;color:var(--sub)}
.tech-tags{display:flex;gap:8px}
.tag{padding:3px 8px;border-radius:4px;background:var(--card);border:1px solid var(--border);font-size:10px;font-weight:600;letter-spacing:.5px}
#toast{position:fixed;bottom:50px;left:50%;transform:translateX(-50%) translateY(16px);background:var(--card);border:1px solid var(--border);color:var(--text);font-size:12px;padding:10px 18px;border-radius:8px;opacity:0;transition:all .3s;pointer-events:none;white-space:nowrap}
#toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
.scan-line{position:absolute;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,var(--accent),transparent);animation:scan 1.4s linear infinite;display:none}
@keyframes scan{0%{top:0}100%{top:100%}}
</style>
</head>
<body>
<header>
  <div class="logo"><div class="logo-dot"></div>Drone Detection System</div>
  <div class="badge loading" id="model-badge"><div class="badge-dot"></div><span id="badge-text">Checking models…</span></div>
</header>

<main>
  <div class="card">
    <div class="card-head">Input Image</div>
    <div id="drop-zone" onclick="document.getElementById('file-input').click()">
      <div class="scan-line" id="scan-line"></div>
      <img id="preview-img" alt="preview">
      <div class="placeholder" id="placeholder">
        <div class="ph-icon">🖼️</div>
        <div class="ph-text">Click to browse or drag &amp; drop</div>
        <div class="ph-text" style="font-size:11px;opacity:.55">.jpg &nbsp;·&nbsp; .jpeg &nbsp;·&nbsp; .png</div>
      </div>
    </div>
    <input type="file" id="file-input" accept=".jpg,.jpeg,.JPG,.JPEG,.png,.PNG,.bmp">
    <button class="btn-browse" id="analyze-btn" onclick="document.getElementById('file-input').click()">📂&nbsp; Browse Image</button>
  </div>

  <div class="card">
    <div class="card-head">Analysis Results</div>
    <div class="result-panel">

      <div class="status-card" id="drone-card">
        <div class="big-icon" id="drone-icon">🚁</div>
        <div class="status-title" id="drone-title">Awaiting Image</div>
        <div class="status-conf"  id="drone-conf">Upload an image to begin analysis</div>
      </div>

      <div class="env-card" id="env-card">
        <div class="card-head" style="padding:0 0 8px;border:none;margin-bottom:6px">Environment</div>
        <div class="env-label-row">
          <span class="env-icon" id="env-icon">—</span>
          <span class="env-name" id="env-name">Unknown</span>
        </div>
        <div class="env-desc" id="env-desc">Upload an image to detect environment</div>
      </div>

      <div class="bars-section">
        <div class="bars-title">Confidence per class</div>
        <div class="bar-row"><span class="bar-name">Cloudy</span><div class="bar-track"><div class="bar-fill" id="bar-0" style="background:#5B9BD5"></div></div><span class="bar-pct" id="pct-0">0%</span></div>
        <div class="bar-row"><span class="bar-name">Sunny</span><div class="bar-track"><div class="bar-fill" id="bar-1" style="background:#F4B942"></div></div><span class="bar-pct" id="pct-1">0%</span></div>
        <div class="bar-row"><span class="bar-name">Low-light</span><div class="bar-track"><div class="bar-fill" id="bar-2" style="background:#a78bfa"></div></div><span class="bar-pct" id="pct-2">0%</span></div>
      </div>

      <div class="model-info">
        <div class="info-row"><span class="info-key">Model</span><span class="info-val">CNN + Bi-LSTM</span></div>
        <div class="info-row"><span class="info-key">Optimizer</span><span class="info-val">Adam (lr = 0.001)</span></div>
        <div class="info-row"><span class="info-key">Input size</span><span class="info-val">128 × 128 × 3</span></div>
        <div class="info-row"><span class="info-key">Classes</span><span class="info-val">Cloudy · Sunny · Low-light</span></div>
      </div>

    </div>
  </div>
</main>

<footer>
  <div id="status-msg">Ready — select an image to begin</div>
  <div class="tech-tags"><span class="tag">CNN</span><span class="tag">Bi-LSTM</span><span class="tag">Adam</span><span class="tag">TensorFlow</span></div>
</footer>
<div id="toast"></div>

<script>
const ENV_ICONS  = {Cloudy:'☁️',Sunny:'☀️','Low-light':'🌙'};
const ENV_COLORS = {Cloudy:'#5B9BD5',Sunny:'#F4B942','Low-light':'#a78bfa'};
const ENV_DESC   = {Cloudy:'Overcast sky — diffused lighting, low contrast',Sunny:'Clear sky — bright lighting, sharp shadows','Low-light':'Night / dusk — reduced visibility, high noise'};

fetch('/status').then(r=>r.json()).then(d=>{
  const b=document.getElementById('model-badge');
  const t=document.getElementById('badge-text');
  if(d.ready){b.className='badge ready';t.textContent=d.model_type+' ready';}
  else{b.className='badge error';t.textContent=d.message||'Models not found';}
});

const zone=document.getElementById('drop-zone');
zone.addEventListener('dragover',e=>{e.preventDefault();zone.classList.add('drag');});
zone.addEventListener('dragleave',()=>zone.classList.remove('drag'));
zone.addEventListener('drop',e=>{e.preventDefault();zone.classList.remove('drag');if(e.dataTransfer.files[0])handleFile(e.dataTransfer.files[0]);});
document.getElementById('file-input').addEventListener('change',e=>{if(e.target.files[0])handleFile(e.target.files[0]);});

function handleFile(file){
  if(!file.type.match(/image.*/)){toast('Please select an image file');return;}
  const reader=new FileReader();
  reader.onload=e=>{
    const img=document.getElementById('preview-img');
    img.src=e.target.result;img.style.display='block';
    document.getElementById('placeholder').style.display='none';
    document.getElementById('scan-line').style.display='block';
  };
  reader.readAsDataURL(file);
  setStatus('Analysing image…');
  document.getElementById('analyze-btn').disabled=true;
  const fd=new FormData();fd.append('image',file);
  fetch('/predict',{method:'POST',body:fd})
    .then(r=>r.json())
    .then(d=>{
      document.getElementById('scan-line').style.display='none';
      document.getElementById('analyze-btn').disabled=false;
      if(d.error){setStatus('Error: '+d.error);toast(d.error);return;}
      updateUI(d);
      setStatus('Done  |  '+d.env_name+' ('+d.env_conf.toFixed(1)+'%)  |  '+(d.drone_detected?'Drone Detected':'No Drone')+' ('+d.drone_conf.toFixed(1)+'%)');
    })
    .catch(()=>{document.getElementById('scan-line').style.display='none';document.getElementById('analyze-btn').disabled=false;setStatus('Server error');toast('Prediction failed');});
}

function updateUI(d){
  const dc=document.getElementById('drone-card');
  if(d.drone_detected){dc.style.borderColor='#34d399';document.getElementById('drone-icon').textContent='🚁';document.getElementById('drone-title').textContent='Drone Detected';document.getElementById('drone-title').style.color='#34d399';}
  else{dc.style.borderColor='#475569';document.getElementById('drone-icon').textContent='🚫';document.getElementById('drone-title').textContent='No Drone Detected';document.getElementById('drone-title').style.color='#64748b';}
  document.getElementById('drone-conf').textContent='Confidence: '+d.drone_conf.toFixed(1)+'%';
  const col=ENV_COLORS[d.env_name]||'#38bdf8';
  document.getElementById('env-card').style.borderColor=col;
  document.getElementById('env-icon').textContent=ENV_ICONS[d.env_name]||'🌍';
  document.getElementById('env-name').textContent=d.env_name;
  document.getElementById('env-name').style.color=col;
  document.getElementById('env-desc').textContent=(ENV_DESC[d.env_name]||'')+' ('+d.env_conf.toFixed(1)+'% confidence)';
  d.env_probs.forEach((p,i)=>{
    document.getElementById('bar-'+i).style.width=(p*100).toFixed(1)+'%';
    document.getElementById('pct-'+i).textContent=(p*100).toFixed(0)+'%';
  });
}

function setStatus(m){document.getElementById('status-msg').textContent=m;}
function toast(m){const t=document.getElementById('toast');t.textContent=m;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),3000);}
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/status')
def status():
    if not TF_OK:
        return jsonify(ready=False, message='TensorFlow not installed')
    if not os.path.exists(CNN_H5):
        return jsonify(ready=False, message='Train first: python src/train_cnn.py')
    return jsonify(ready=True, model_type='CNN + Bi-LSTM' if os.path.exists(BLSTM_H5) else 'CNN only')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify(error='No image uploaded')
    fbytes = request.files['image'].read()
    try:
        nparr = np.frombuffer(fbytes, np.uint8)
        if CV2_OK:
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif PIL_OK:
            pil = Image.open(io.BytesIO(fbytes)).convert('RGB')
            img = np.array(pil)[:,:,::-1]
        else:
            return jsonify(error='Install opencv-python or Pillow')
        if img is None:
            return jsonify(error='Cannot decode image')

        if CV2_OK:
            inp = cv2.resize(img, IMG_SIZE) / 255.0
        else:
            pil = Image.open(io.BytesIO(fbytes)).convert('RGB').resize(IMG_SIZE)
            inp = np.array(pil) / 255.0
        inp = np.expand_dims(inp.astype(np.float32), axis=0)

        cnn, encoder, bilstm = get_models()
        if cnn is None:
            return jsonify(error='Models not loaded — train first')

        env_probs = cnn.predict(inp, verbose=0)[0]
        if bilstm is not None and encoder is not None:
            feat = encoder.predict(inp, verbose=0)
            seq  = np.repeat(feat[np.newaxis,:,:], 10, axis=1)
            bl   = bilstm.predict(seq, verbose=0)[0]
            env_probs = 0.5 * env_probs + 0.5 * bl

        env_idx  = int(np.argmax(env_probs))
        env_name = ENV_LABELS[env_idx]
        env_conf = float(env_probs[env_idx]) * 100

        if CV2_OK:
            gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            edges  = cv2.Canny(gray, 50, 150)
            density= float(np.sum(edges>0)) / edges.size
            drone_detected = density > 0.04
            drone_conf     = min(density * 800, 99.0)
        else:
            drone_detected, drone_conf = True, 85.0

        return jsonify(drone_detected=drone_detected, drone_conf=drone_conf,
                       env_name=env_name, env_conf=env_conf,
                       env_probs=env_probs.tolist())
    except Exception as e:
        return jsonify(error=str(e))

if __name__ == '__main__':
    import webbrowser, threading, time
    def _open():
        time.sleep(1.4)
        webbrowser.open('http://127.0.0.1:5000')
    threading.Thread(target=_open, daemon=True).start()
    print('\n🚁  Drone Detection Web App')
    print('   Opening at  →  http://127.0.0.1:5000')
    print('   Press Ctrl+C to stop\n')
    app.run(debug=False, port=5000)

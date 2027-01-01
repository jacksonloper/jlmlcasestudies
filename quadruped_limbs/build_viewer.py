"""Inline results/iter_*.json into a single self-contained replay page (viewer.html)."""
import json
from pathlib import Path

ROOT = Path(__file__).parent
runs = []
for p in sorted(ROOT.glob("results/iter_*.json"), key=lambda p: int(p.stem.split("_")[1])):
    d = json.loads(p.read_text())
    frames = [[f["p"], f["R"], [f["legs"][n] for n in ("FL", "FR", "BL", "BR")]] for f in d["frames"]]
    runs.append({"iter": d["iter"], "distance": d["distance"], "frames": frames})

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four limbs, four authors</title>
<style>
:root{--bg:#f6f5f1;--fg:#1d1d1b;--mut:#6b6a65;--line:#d9d6cd;--card:#fff;--acc:#c2410c;--pos:#2f6f4f;--neg:#a23b3b}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#eceae4;--mut:#9a978e;--line:#34332f;--card:#1f1f1d;--acc:#f08a4b;--pos:#6fbf95;--neg:#e07a7a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:20px 16px 40px}h1{font-size:22px;margin:0 0 4px}p{color:var(--mut);margin:0 0 14px}
canvas{width:100%;display:block;background:var(--card);border:1px solid var(--line);border-radius:10px}
.bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(70px,1fr));gap:6px;margin:12px 0}
.bars button{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 4px;cursor:pointer;text-align:center}
.bars button[aria-pressed=true]{border-color:var(--acc);box-shadow:0 0 0 1px var(--acc)}
.bars small{display:block;color:var(--mut);font-size:12px}.bars b{font-variant-numeric:tabular-nums}
.row{display:flex;gap:12px;align-items:center;margin-top:10px;color:var(--mut);font-variant-numeric:tabular-nums}
.row button{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:5px 14px;cursor:pointer}
input[type=range]{flex:1}
</style></head><body><main>
<h1>Four limbs, four authors</h1>
<p>Each leg's controller was written by a separate agent that could not talk to the others. Score is forward (+x) distance after 10 s. Pick a round to replay it.</p>
<div class="bars" id="bars"></div>
<canvas id="c" width="1760" height="900"></canvas>
<div class="row"><button id="play">Pause</button><input id="scrub" type="range" min="0" max="249" value="0" aria-label="Time"><span id="lab"></span></div>
</main><script>
const RUNS=__DATA__;
const cv=document.getElementById('c'),g=cv.getContext('2d'),bars=document.getElementById('bars'),scrub=document.getElementById('scrub'),lab=document.getElementById('lab'),playB=document.getElementById('play');
let cur=0,fi=0,playing=true,last=0;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
RUNS.forEach((r,i)=>{const b=document.createElement('button');b.innerHTML=`<small>round ${r.iter}</small><b style="color:var(${r.distance>=0?'--pos':'--neg'})">${r.distance>=0?'+':''}${r.distance.toFixed(2)} m</b>`;b.onclick=()=>{cur=i;fi=0;playing=true;playB.textContent='Pause';sel()};bars.appendChild(b)});
function sel(){[...bars.children].forEach((b,i)=>b.setAttribute('aria-pressed',i===cur))}
playB.onclick=()=>{playing=!playing;playB.textContent=playing?'Pause':'Play'};
scrub.oninput=()=>{fi=+scrub.value;playing=false;playB.textContent='Play'};
const S=230;let cam=[0,0];
function P(p){const dx=p[0]-cam[0],dy=p[1]-cam[1];return[cv.width/2+(dx-0.5*dy)*S,cv.height*0.66-(p[2]+0.32*dy)*S]}
function line(a,b,w,col){g.strokeStyle=col;g.lineWidth=w;g.lineCap='round';g.beginPath();g.moveTo(...P(a));g.lineTo(...P(b));g.stroke()}
function draw(){
 const run=RUNS[cur],F=run.frames,f=F[Math.min(Math.floor(fi),F.length-1)],p=f[0],R=f[1];
 cam=[p[0],p[1]];const fg=css('--fg'),mut=css('--mut'),ln=css('--line'),acc=css('--acc');
 g.clearRect(0,0,cv.width,cv.height);
 const x0=Math.floor(cam[0])-5,y0=Math.floor(cam[1])-4;
 for(let x=x0;x<=x0+10;x++){line([x,y0,0],[x,y0+8,0],x===0?4:1.5,x===0?acc:ln)}
 for(let y=y0;y<=y0+8;y++){line([x0,y,0],[x0+10,y,0],1.5,ln)}
 g.fillStyle=mut;g.font='26px system-ui';for(let x=x0;x<=x0+10;x++){const q=P([x,cam[1]-1.6,0]);g.fillText(x+' m',q[0]-18,q[1]+30)}
 g.strokeStyle=acc;g.lineWidth=3;g.setLineDash([8,8]);g.beginPath();F.slice(0,Math.floor(fi)+1).forEach((h,i)=>{const q=P([h[0][0],h[0][1],0]);i?g.lineTo(...q):g.moveTo(...q)});g.stroke();g.setLineDash([]);
 const W=(lx,ly,lz)=>[p[0]+R[0]*lx+R[1]*ly+R[2]*lz,p[1]+R[3]*lx+R[4]*ly+R[5]*lz,p[2]+R[6]*lx+R[7]*ly+R[8]*lz];
 const legs=f[2],order=[1,3,0,2];
 const drawLeg=i=>{const L=legs[i];line(L[0],L[1],16,mut);line(L[1],L[2],12,mut);const q=P(L[2]);g.fillStyle=L[3]?acc:mut;g.beginPath();g.arc(q[0],q[1],11,0,7);g.fill()};
 const body=()=>{const c=[[.32,.13],[.32,-.13],[-.32,-.13],[-.32,.13]];for(const z of[-.05,.05]){g.beginPath();c.forEach((k,i)=>{const q=P(W(k[0],k[1],z));i?g.lineTo(...q):g.moveTo(...q)});g.closePath();g.fillStyle=css('--card');g.fill();g.strokeStyle=fg;g.lineWidth=4;g.stroke()}
  c.forEach(k=>line(W(k[0],k[1],-.05),W(k[0],k[1],.05),4,fg));line(W(.32,0,0),W(.46,0,0),8,acc)};
 const rightFirst=R[4]>=-0.2; // draw far-side legs first
 (rightFirst?[1,3]:[0,2]).forEach(drawLeg);body();(rightFirst?[0,2]:[1,3]).forEach(drawLeg);
 // minimap
 const mx=cv.width-330,my=30,ms=24;g.fillStyle=css('--bg');g.strokeStyle=ln;g.lineWidth=2;g.fillRect(mx,my,300,300);g.strokeRect(mx,my,300,300);
 const M=(x,y)=>[mx+150-y*ms,my+190-x*ms];g.strokeStyle=ln;g.beginPath();g.moveTo(...M(0,-6));g.lineTo(...M(0,6));g.moveTo(...M(-4,0));g.lineTo(...M(7.5,0));g.stroke();
 g.save();g.beginPath();g.rect(mx,my,300,300);g.clip();g.strokeStyle=acc;g.lineWidth=3;g.beginPath();F.slice(0,Math.floor(fi)+1).forEach((h,i)=>{const q=M(h[0][0],h[0][1]);i?g.lineTo(...q):g.moveTo(...q)});g.stroke();g.restore();
 g.fillStyle=mut;g.font='22px system-ui';g.fillText('top view, +x up',mx+8,my+292);
 scrub.max=F.length-1;scrub.value=Math.floor(fi);lab.textContent=`round ${run.iter} · t=${(Math.floor(fi)/25).toFixed(1)}s · x=${p[0]>=0?'+':''}${p[0].toFixed(2)} m`;
}
function tick(ts){const dt=Math.min(100,ts-last);last=ts;if(playing){fi+=dt/40;if(fi>=RUNS[cur].frames.length+25)fi=0}draw();requestAnimationFrame(tick)}
sel();requestAnimationFrame(tick);
</script></body></html>"""
(ROOT / "viewer.html").write_text(HTML.replace("__DATA__", json.dumps(runs, separators=(",", ":"))))
print("wrote viewer.html with", len(runs), "rounds")

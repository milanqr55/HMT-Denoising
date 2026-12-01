"""Render manuscript figures from archived fits. Run from any directory."""
from pathlib import Path
from io import BytesIO
import json
import sys
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("MATLAB 1D reproduction","MATLAB 2D reproduction")]
import run_section3_biorthogonal as signals
import run_biorthogonal_wavelet_pilot as images

OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE = "#086783"
BLACK = "#202528"


def label(c, x, y, text, size=8, bold=False):
    c.setFillColor(BLACK)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawString(x, y, text)


def curve(c, xs, ys, color, width):
    path = c.beginPath()
    path.moveTo(xs[0],ys[0])
    for x,y in zip(xs[1:],ys[1:]):
        path.lineTo(x,y)
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.drawPath(path)


def signal_figures():
    rows = json.loads((signals.OUT/"results.json").read_text())["rows"]
    controls = json.loads((signals.OUT/"noise_control.json").read_text())
    c = Canvas(str(OUT/"signal_intervals.pdf"),pagesize=(472,345))
    for i,title in enumerate(("Noisy observation","Lowest full-tree MSE","Highest full-tree MSE")):
        label(c,28+i*150,331,title,9,True)
    cases = (("Lorenz","lorenz_x_noise_replication_n5",20261221,0,90),
             ("Bumps","bumps_mechanism_pilot",20270101,910,1060),
             ("Doppler","doppler_mechanism_pilot",20270102,180,350))
    for j,(name,stem,seed,start,stop) in enumerate(cases):
        data = signals.read_archive((signals.HERE/"results"/(stem+".mat")).read_bytes())
        clean = data["cleanSignal"]
        noisy = data.get("noisySignal",clean+signals.matlab_normals(seed,len(clean)))
        matched = sorted((r for r in rows if r["signal"]==name and r["noise_seed"]==seed),key=lambda r:r["tree"])
        traces = [(noisy,"Input",np.mean((noisy-clean)**2))]
        for r in (matched[0],matched[-1]):
            wave = r["wavelet"]
            if r["source"] == "archive":
                e = next(e for e in data["entries"] if e["wavelet"]==wave and e.get("noiseSeed",seed)==seed)
                estimate = e["fullEstimate"]
            else:
                fit = json.loads((signals.OUT/f"{name}_{seed}_{wave}.json").read_text())
                model = tuple(np.array(v) for v in fit["model"])
                bank = signals.filter_bank(wave)
                coef = signals.analysis(noisy[:,None],bank[0]).ravel()
                standardized = coef.copy()
                for sl,g in zip(signals.SLICES,np.sqrt(controls[wave]["variance"])):
                    standardized[sl] /= g
                _, posterior = signals.estep(standardized[None],signals.SLICES,*model)
                for level,sl in enumerate(signals.SLICES):
                    var = model[2][0,level,:,None]
                    coef[sl] *= (np.exp(posterior[level][0])*np.maximum(1-1/var,0)).sum(axis=0)
                estimate = signals.synthesis(coef[:,None],bank[1]).ravel()
            np.testing.assert_allclose(np.mean((estimate-clean)**2),r["tree"],rtol=1e-8)
            traces.append((estimate,wave,r["tree"]))
        y = 241-103*j
        label(c,2,y+69,("Lorenz x" if name=="Lorenz" else name),9,True)
        values = np.stack([a[start:stop] for a in [clean,*[t[0] for t in traces]]])
        lo,hi = np.floor(values.min()),np.ceil(values.max())
        for i,(arr,w,mse) in enumerate(traces):
            x = 28+150*i
            label(c,x,y+55,f"{w}   MSE {mse:.4f}",8)
            xs = np.linspace(x,x+134,stop-start)
            for tick in (lo,hi):
                yy = y+(tick-lo)/(hi-lo)*49
                curve(c,[x,x+134],[yy,yy],"#dddddd",.35)
                if i==0: label(c,4,yy-2,f"{tick:g}",7)
            curve(c,xs,y+49*(arr[start:stop]-lo)/(hi-lo),BLUE,.85)
            c.setDash(2,1.5)
            curve(c,xs,y+49*(clean[start:stop]-lo)/(hi-lo),BLACK,.75)
            c.setDash()
            label(c,x,y-10,str(start+1),7)
            label(c,x+115,y-10,str(stop),7)
    label(c,28,8,"Sample index",8)
    c.save()

    bumps = sorted((r for r in rows if r["signal"]=="Bumps"),key=lambda r:r["tree"])
    c = Canvas(str(OUT/"bumps_tree_gain.pdf"),pagesize=(390,180))
    xx = lambda v: 57+(v-.07)*1360
    for i,r in enumerate(bumps):
        y = 153-i*13
        label(c,8,y-2,r["wavelet"])
        a,b=xx(r["local"]),xx(r["tree"])
        curve(c,[a,b],[y,y],"#929da0",.9)
        c.setStrokeColor(BLUE); c.setFillColor("white"); c.circle(a,y,2.7,fill=1)
        c.setFillColor(BLUE); c.circle(b,y,2.7,fill=1)
    for v in (.10,.15,.20,.25,.30):
        label(c,xx(v)-8,19,f"{v:.2f}",7)
    label(c,63,168,"Open circle: coefficient-only       Filled circle: full tree",9)
    label(c,132,4,"Whole-signal MSE",8)
    c.save()


def image_figure():
    spin = images.spin
    old = images.read_json(spin.OUT/"results.json")["images"]
    control = images.read_json(images.OUT/"noise_control.json")
    layout = spin.geometry()
    order = [np.arange(s*s) for s in (64,128,256)]
    c = Canvas(str(OUT/"image_patches.pdf"),pagesize=(472,340))
    for i,title in enumerate(("Location","Clean patch","Noisy patch","Lowest MSE","Highest MSE")):
        label(c,3+i*94,328,title,9,True)
    # Upper-left (column,row) in the clean 512-square reference.
    for j,(name,x,y) in enumerate((("lena",116,168),("barbara",224,170),("painting",62,256))):
        state = images.read_json(images.OUT/name/"checkpoint.json")
        if name!="painting":
            data,_ = spin.fixture(images.HERE/spin.SOURCES[name])
            clean = data["cleanImage"].reshape(spin.SHAPE,order="F")
            if name=="lena":
                noise = data["noisyImage"].reshape(spin.SHAPE,order="F")-clean
            fits = {e["wavelet"]:e for e in data["entries"]}
            scores = {w:v["grids"]["64"]["tree_mse"] for w,v in old[name]["trials"]["archive"].items()}
        else:
            clean = np.array(Image.open(images.PAINTING).convert("RGB"),float) @ [.299,.587,.114]
            fits = images.read_json(images.PAINTING_OUT/"fits.json")["fits"]
            scores = {w:v["tree_mse"] for w,v in images.read_json(images.PAINTING_OUT/"results.json")["uncompressed"].items()}
        for w,v in state["trials"]["archive"]["scores"].items():
            if w in scores: np.testing.assert_allclose(scores[w],v["spun_mse"][1],atol=1e-8)
            scores[w]=v["spun_mse"][1]
        assert len(scores)==8
        noisy=clean+noise
        panels=[clean,clean,noisy]
        labels=[name.capitalize(),"",f"MSE {np.mean(noise**2):.2f}"]
        for w in (min(scores,key=scores.get),max(scores,key=scores.get)):
            model=(state["fits"] if w in images.LOW_PASS else fits)[w]["models"]
            model=[{k:np.array(v) for k,v in m.items()} for m in model]
            gains=np.sqrt(control[w]["noise_variance_ratio"]) if w in images.LOW_PASS else None
            _,pair=images.spin_estimates(noisy,w,model,gains,layout,order)
            np.testing.assert_allclose(np.mean((pair[1]-clean)**2),scores[w],atol=1e-8)
            panels.append(pair[1])
            labels.append(f"{w}   {scores[w]:.2f}")
        for i,(arr,tag) in enumerate(zip(panels,labels)):
            px=3+i*94; py=228-j*107; side=85
            display=arr if i==0 else arr[y:y+80,x:x+80]
            pixels=Image.fromarray(np.clip(np.rint(display),0,255).astype("uint8"))
            c.drawImage(ImageReader(pixels),px,py,side,side)
            if i==0:
                for col,lw in (("white",1.9),(BLACK,.8)):
                    c.setStrokeColor(col);c.setLineWidth(lw)
                    c.rect(px+side*x/512,py+side*(512-y-80)/512,side*80/512,side*80/512)
            label(c,px,py-10,tag,8,i==0)
        print(name,labels,flush=True)
    c.save()


if __name__=="__main__":
    signal_figures()
    image_figure()

"""Paired Section 3 extension. Run with Python, NumPy and Pillow installed."""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

from run_doppler_sure_kl import atomic_json, detail_slices, estep, normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "MATLAB 2D reproduction"))
from analyze_quadtree_posterior_information import read_archive, split
from run_biorthogonal_wavelet_pilot import filter_bank
from run_quadtree_cycle_spinning import merge

OUT = HERE / "results" / "section3_biorthogonal_v1"
N = 4096
LEVELS = 12
SLICES = detail_slices(N, LEVELS)
WAVES = ("bior1.3", "bior4.4")
FLOOR = 1e-8


def matlab_normals(seed, count):
    """MT19937 and 256-strip normal ziggurat, checked against archived draws."""
    rng = np.random.RandomState(int(seed))
    radius = 3.6541528853610088
    bounds = np.zeros(257)
    area = radius*math.exp(-radius**2/2) + math.sqrt(math.pi/2)*math.erfc(radius/math.sqrt(2))
    bounds[255:] = radius, area/math.exp(-radius**2/2)
    for i in range(254, 0, -1):
        bounds[i] = math.sqrt(-2*math.log(area/bounds[i+1]+math.exp(-bounds[i+1]**2/2)))
    values = []
    while len(values) < count:
        u, v = map(int, rng.randint(0, 2**32, size=2, dtype=np.uint32))
        i = v >> 24
        x = (((u >> 3)*16777216.0+(v & 16777215))*2**-52-1)*bounds[i+1]
        if abs(x) >= bounds[i]:
            if i < 255:
                f0, f1 = np.exp(-bounds[i:i+2]**2/2)
                if f1+rng.random_sample()*(f0-f1) >= math.exp(-x*x/2):
                    continue
            else:
                while True:
                    tail = -math.log(rng.random_sample())/radius
                    if -2*math.log(rng.random_sample()) > tail**2:
                        break
                x = math.copysign(radius+tail, x)
        values.append(x)
    return np.asarray(values)


def analysis(signal, bank):
    low = signal
    details = []
    for _ in range(LEVELS):
        low, band = split(low, *bank)
        details.append(band)
    return np.concatenate([low, *reversed(details)])


def synthesis(coef, bank):
    low = coef[:1]
    for sl in SLICES:
        low = merge(low, coef[sl], *bank)
    return low


def calibration(wave):
    dec, rec = filter_bank(wave)
    # The transpose of an analysis step uses its own taps for synthesis.
    # Periodicity makes every row at one scale a translation of its first row.
    unit = np.zeros((N, LEVELS))
    for j, sl in enumerate(SLICES):
        unit[sl.start, j] = 1
    rows = synthesis(unit, dec).T
    gain = np.linalg.norm(rows, axis=1)
    edge = [[rows[j-1] @ np.roll(rows[j], k*(N >> j))/(gain[j-1]*gain[j])
             for k in (0, 1)] for j in range(1, LEVELS)]
    noise = np.random.default_rng(47011).standard_normal((N, 512))
    c = analysis(noise, dec)
    error = np.max(abs(synthesis(c[:, :2], rec)-noise[:, :2]))
    assert error < 1e-9
    variance = [np.mean(c[sl]**2) for sl in SLICES]
    emp = [[np.mean(c[SLICES[j-1]]*c[SLICES[j]][k::2])/(gain[j-1]*gain[j])
            for k in (0, 1)] for j in range(1, LEVELS)]
    # The coarsest detail has only one observation per independent realization.
    for j in range(LEVELS):
        assert abs(variance[j]/gain[j]**2-1) < 7*np.sqrt(2/(512*2**j))
        if j:
            assert np.max(abs(np.subtract(emp[j-1], edge[j-1]))) < 7/np.sqrt(512*2**(j-1))
    return gain, dict(variance=(gain**2).tolist(), edge=edge, empirical_variance=variance,
                      empirical_edge=emp, reconstruction_error=error, draws=512, seed=47011)


def initial_model(x):
    v = np.zeros((1, LEVELS, 2))
    for j in range(1, LEVELS):
        b = x[SLICES[j]]
        lo, hi = b.min(), b.max()
        mid = (lo+hi)/2
        means = np.array([(lo+mid)/2, (hi+mid)/2])
        var = np.full(2, max(((hi-lo)/2)**2, FLOOR))
        p = np.maximum([np.mean(b < mid), np.mean(b >= mid)], np.finfo(float).eps)
        p /= p.sum()
        for _ in range(30):
            lp = np.log(np.maximum(p, np.finfo(float).tiny))[:, None] - .5*(
                np.log(var)[:, None]+(b-means[:, None])**2/var[:, None])
            q = np.exp(normalize(lp[None])[0])
            mass = q.sum(axis=1)
            p = mass/len(b)
            means[:] = 0
            var = np.maximum((q*b**2).sum(axis=1)/mass, FLOOR)
        v[0,j] = np.sort(var)
    v[:,0] = v[:,1]
    return np.full((1,2), .5), np.full((1,LEVELS,2,2), .5), v


def train(x, seed, warm=None):
    model = initial_model(x) if warm is None else tuple(v.copy() for v in warm)
    if seed is not None:
        root, trans, var = model
        z = .12*matlab_normals(seed, 2+4*(LEVELS-1)+2*LEVELS)
        root *= np.exp(z[:2])
        root /= root.sum()
        trans[:,1:] *= np.exp(z[2:-2*LEVELS].reshape(-1,2,2).transpose(0,2,1))
        trans[:,1:] /= trans[:,1:].sum(axis=2, keepdims=True)
        var[:] = np.maximum(var*np.exp(z[-2*LEVELS:].reshape(LEVELS,2)), FLOOR)
    last = -np.inf
    for iteration in range(20001):
        ll, updated = estep(x[None], SLICES, *model, moments=True)
        value = float(ll[0])
        if not np.isfinite(value) or value < last-1e-8*max(1, abs(value)):
            raise ValueError("Invalid EM likelihood")
        if iteration >= (30 if warm is None else 1) and abs(value-last) <= 1e-7*max(1, abs(last)):
            return model, value, iteration
        last, model = value, updated
    raise ValueError("EM did not converge")


def entropy(p):
    p = p[p > 0]
    return -sum(p*np.log2(p))


def score(x, model, scale, wave, clean):
    prior, trans, var = model
    _, post = estep(x[None], SLICES, *model)
    prior = prior.ravel()
    tree_entropy = entropy(prior)
    node_entropy = tree_entropy
    outputs = np.stack([x*scale]*2, axis=1)
    for j, sl in enumerate(SLICES):
        if j:
            joint = trans[0,j]*prior
            tree_entropy += (entropy(joint)-entropy(prior))*2**j
            prior = joint.sum(axis=1)
            node_entropy += entropy(prior)*2**j
        v = var[0,j,:,None]
        lp = np.log(np.maximum(prior, np.finfo(float).tiny))[:,None]-.5*(np.log(v)+x[sl]**2/v)
        local = np.exp(normalize(lp[None])[0])
        for k, q in enumerate((local, np.exp(post[j][0]))):
            outputs[sl,k] *= (q*np.maximum(1-1/v,0)).sum(axis=0)
    estimates = synthesis(outputs, filter_bank(wave)[1])
    mse = np.mean((estimates-clean[:,None])**2, axis=0)
    return dict(local=mse[0], tree=mse[1], tree_gain=mse[0]-mse[1],
                global_complexity=tree_entropy/(N-1), parent_child_information=(node_entropy-tree_entropy)/(N-2))


def fit_cell(noisy, clean, wave, gain, seed, warm=None):
    scale = np.ones(N)
    for sl, g in zip(SLICES, gain):
        scale[sl] = g
    x = analysis(noisy[:,None], filter_bank(wave)[0]).ravel()/scale
    fits = [train(x, None, warm), train(x, seed)]
    model, _, _ = max(fits, key=lambda f:f[1])
    result = score(x, model, scale, wave, clean)
    result.update(iterations=[f[2] for f in fits], likelihood_standardized=[f[1] for f in fits],
                  selected=int(np.argmax([f[1] for f in fits])), seed=seed,
                  model=[v.tolist() for v in model])
    return result, model

def check_baseline(entry, clean, noisy):
    m = entry["model"]
    model = (m["POS"].reshape(1,2), m["ES"].reshape(LEVELS,2,2).transpose(0,2,1)[None],
             m["SI"].reshape(1,LEVELS,2))
    wave = entry["wavelet"]
    x = analysis(noisy[:,None], filter_bank(wave)[0]).ravel()
    r = score(x, model, np.ones(N), wave, clean)
    for name, archived in (("tree","fullTreeMSE"),("local","localMSE"),
                           ("global_complexity","globalComplexity"),("parent_child_information","stateMutualInformation")):
        np.testing.assert_allclose(r[name],entry[archived],atol=2e-8,rtol=0)


def main():
    import json
    OUT.mkdir(exist_ok=True)
    files = dict(Bumps="bumps_mechanism_pilot", Doppler="doppler_mechanism_pilot",
                 Lorenz="lorenz_x_noise_replication_n5", warm="lorenz_x_mechanism_continuation")
    data = {}
    inputs = {}
    for name, stem in files.items():
        raw = (HERE/"results"/(stem+".mat")).read_bytes()
        inputs[stem] = hashlib.sha256(raw).hexdigest()
        data[name] = read_archive(raw)
    gains = {}
    controls = {}
    for wave in (*WAVES,"haar"):
        gains[wave], controls[wave] = calibration(wave)
    atomic_json(OUT/"noise_control.json",controls)
    seeds = {s:[int(data[s]["noiseSeed"])] for s in ("Bumps","Doppler")}
    seeds["Lorenz"] = list(map(int,data["Lorenz"]["noiseSeeds"]))
    rows = []
    validations = {}
    for signal, wave, index in (("Bumps","db4",3),("Doppler","db6",4)):
        archive = data[signal]
        old = next(e for e in archive["entries"] if e["wavelet"] == wave)
        replay, _ = fit_cell(archive["noisySignal"], archive["cleanSignal"], wave,
                             np.ones(LEVELS), int(archive["noiseSeed"])+1000*index+20)
        difference = replay["tree"]-old["fullTreeMSE"]
        assert abs(difference) < 2e-8
        assert replay["iterations"][replay["selected"]] == old["selectedIterations"]
        validations[signal] = dict(wavelet=wave, tree_mse_difference=difference,
                                   iterations=replay["iterations"])
    for signal, draws in seeds.items():
        archive = data[signal]
        clean = archive["cleanSignal"]
        for seed in draws:
            noise = matlab_normals(seed,N)
            entries = [e for e in archive["entries"] if int(e.get("noiseSeed",seed)) == seed]
            if signal != "Lorenz":
                np.testing.assert_allclose(noise,archive["addedNoise"],rtol=0,atol=2e-12)
                noisy = archive["noisySignal"]
            else:
                noisy = clean+noise
            np.testing.assert_allclose(np.mean(noise**2),entries[0]["inputMSE"],rtol=0,atol=2e-12)
            check_baseline(next(e for e in entries if e["wavelet"]=="haar"),clean,noisy)
            for e in entries:
                rows.append(dict(signal=signal,noise_seed=seed,wavelet=e["wavelet"],source="archive",
                                 local=e["localMSE"],tree=e["fullTreeMSE"],tree_gain=e["treeMSEGain"],
                                 global_complexity=e["globalComplexity"],parent_child_information=e["stateMutualInformation"]))
            for wi,wave in enumerate(WAVES, 9):
                def cached(label, y, x0, start_seed, warm=None):
                    path = OUT/(label+"_"+wave+".json")
                    if path.exists():
                        r = json.loads(path.read_text())
                        return r, tuple(np.array(a) for a in r["model"])
                    r, model = fit_cell(y,x0,wave,gains[wave],start_seed,warm)
                    atomic_json(path,r)
                    return r, model
                warm = None
                if signal == "Lorenz":
                    ref = data["warm"]
                    _, warm = cached("warm_reference",ref["noisySignal"],ref["cleanSignal"],
                                     int(ref["noiseSeed"])+1000*wi+20)
                r, _ = cached(f"{signal}_{seed}",noisy,clean,seed+1000*wi+20,warm)
                rows.append(dict(signal=signal,noise_seed=seed,wavelet=wave,source="new",
                                 **{k:r[k] for k in ("local","tree","tree_gain","global_complexity","parent_child_information")}))
                print(signal,seed,wave,r["iterations"],r["tree"],flush=True)
    paired = []
    for signal, draws in seeds.items():
        for seed in draws:
            group = [row for row in rows if row["signal"] == signal and row["noise_seed"] == seed]
            best = min((row for row in group if row["source"] == "archive"), key=lambda r:r["tree"])
            for row in group:
                if row["source"] == "new":
                    paired.append(dict(signal=signal, noise_seed=seed, wavelet=row["wavelet"],
                                       archived_leader=best["wavelet"], excess_mse=row["tree"]-best["tree"]))
    atomic_json(OUT/"results.json",dict(inputs=inputs, validations=validations, rows=rows, paired=paired))


if __name__ == "__main__":
    main()

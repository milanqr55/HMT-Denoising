"""Paired Doppler pilot for SURE and posterior-KL-modulated denoising.

Run from any directory with NumPy installed. The archived MATLAB pilot
supplies the clean signal and exact Rice-convention filters. All noise draws
are new. Each trial is saved before proceeding to the next.
"""

import argparse
import hashlib
import itertools
import json
import platform
import runpy
import time
from pathlib import Path
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "results" / "doppler_crouse_wavelet_selection_sd7_v1.mat"
OUT = HERE / "results" / "doppler_sure_kl_v1"
RULES = ("fixed_sym4_full", "likelihood_full", "sure_uniform", "sure_kl")
GATES = ("local", "uniform_25", "uniform_50", "uniform_75", "full", "kl_up", "kl_down")
UNIFORM = (0, 1, 2, 3, 4)
KL = (0, 5, 2, 6, 4)
BASELINE = (0, 4)
FLOOR = 1e-8
TOL = 1e-7
MIN_ITER = 20
MAX_ITER = 1200
STARTS = 2
PROBE_PAIRS = 4
STEP = 0.05
KL_HALF_WEIGHT_BITS = 0.1
NOISE_VARIANCE = 1.0
BASE_SEED = 2026112000
LN2 = np.log(2.0)
TINY = np.finfo(float).tiny


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic_text(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_fixture():
    mat = runpy.run_path(str(HERE.parent / "MATLAB 2D reproduction" /
                             "analyze_quadtree_posterior_information.py"))
    raw = SOURCE.read_bytes()
    elements = mat["elements"]
    kind, array = next(elements(memoryview(raw)[128:]))
    if kind == 15:
        kind, array = next(elements(memoryview(zlib.decompress(array))))
    prior = mat["matrix"](kind, array)
    settings = prior["settings"]
    waves = settings["wavelets"]
    assert prior["complete"] == 1 and len(prior["clean"]) == 1024
    assert settings["levels"] == 7 and settings["fixedWavelet"] == waves[0] == "sym4"
    assert np.isclose(np.std(prior["clean"], ddof=1), 7) and settings["noiseVariance"] == 1
    return prior["clean"], list(zip(waves, prior["filters"])), sha(raw)


def detail_slices(length, levels):
    roots = length >> levels
    return [slice(roots << j, roots << (j + 1)) for j in range(levels)]


def dwt(data, low, levels):
    """Rice Idwt ordering, with the scale coefficients first."""
    high = low[::-1] * (-1.0)**np.arange(len(low))
    approximation = data
    details = []
    for _ in range(levels):
        n = approximation.shape[-1]
        ix = (2*np.arange(n//2)[:, None] + np.arange(len(low))) % n
        samples = approximation[..., ix]
        details.append((samples*high).sum(axis=-1))
        approximation = (samples*low).sum(axis=-1)
    return np.concatenate([approximation, *reversed(details)], axis=-1)


def idwt(coefficients, low, levels):
    high = low[::-1] * (-1.0)**np.arange(len(low))
    roots = len(coefficients) >> levels
    approximation = coefficients[:roots]
    for sl in detail_slices(len(coefficients), levels):
        detail = coefficients[sl]
        n = 2*len(detail)
        ix = (2*np.arange(n//2)[:, None] + np.arange(len(low))) % n
        out = np.zeros(n)
        np.add.at(out, ix, approximation[:, None]*low + detail[:, None]*high)
        approximation = out
    return approximation


def normalize(log_weights):
    return log_weights - np.logaddexp(log_weights[:, 0], log_weights[:, 1])[:, None]


def initial_variance(x, slices):
    """Zero-mean two-component initialization used by indmixmod_fixed."""
    out = []
    for sl in slices:
        band = x[:, sl]
        low = band.min(axis=-1)
        high = band.max(axis=-1)
        div = (low + high)/2
        initial_mean = np.stack(((low+div)/2, (high+div)/2), axis=1)
        variance = np.maximum(((high-low)/2)**2, FLOOR)
        variance = np.repeat(variance[:, None], 2, axis=1)
        small = (band < div[:, None]).mean(axis=1)
        p = np.maximum(np.stack((small, 1-small), axis=1), np.finfo(float).eps)
        p = p / p.sum(axis=1, keepdims=True)
        for k in range(40):
            residual = band[:, None, :] - initial_mean[:, :, None] if k == 0 else band[:, None, :]
            logp = np.log(np.maximum(p, TINY))[:, :, None] - 0.5*(
                np.log(variance)[:, :, None] + residual**2/variance[:, :, None])
            q = np.exp(normalize(logp))
            mass = q.sum(axis=-1)
            p = mass / band.shape[-1]
            variance = np.maximum((q*band[:, None, :]**2).sum(axis=-1)
                                  / np.maximum(mass, TINY), FLOOR)
        out.append(np.sort(variance, axis=1))
    return np.stack(out, axis=1)


def transition_update(counts, previous):
    mass = counts.sum(axis=1, keepdims=True)
    normalized = counts / np.maximum(mass, TINY)
    return np.where(mass > TINY, normalized, previous)


def estep(x, slices, root, trans, variance, moments=False):
    """Vectorized log-domain E-step. Edges run from each parent to two children."""
    levels = len(slices)
    inside, messages = [None]*levels, [None]*levels
    transition = np.log(np.maximum(trans, TINY))
    for j in range(levels-1, -1, -1):
        var = variance[:, j, :, None]
        inside[j] = -0.5*(np.log(2*np.pi*var) + x[:, None, slices[j]]**2/var)
        if j+1 < levels:
            inside[j] += messages[j+1][:, :, ::2] + messages[j+1][:, :, 1::2]
        if j:
            t = transition[:, j]
            messages[j] = np.logaddexp(inside[j][:, 0, None] + t[:, 0, :, None],
                                       inside[j][:, 1, None] + t[:, 1, :, None])
    outside = np.log(np.maximum(root, TINY))[:, :, None]
    ll = np.logaddexp(outside[:, 0]+inside[0][:, 0],
                      outside[:, 1]+inside[0][:, 1]).sum(axis=1)
    log_gamma = []
    updated_root = root.copy()
    updated_trans = trans.copy()
    updated_var = variance.copy()
    for j in range(levels):
        if j:
            context = np.repeat(outside+inside[j-1], 2, axis=2)-messages[j]
            t = transition[:, j]
            across = context[:, None, :, :] + t[:, :, :, None]
            outside = np.logaddexp(across[:, :, 0], across[:, :, 1])
            outside -= outside.max(axis=1, keepdims=True)
            if moments:
                a = across + inside[j][:, :, None, :]
                log_norm = np.logaddexp(np.logaddexp(a[:, 0, 0], a[:, 0, 1]),
                                        np.logaddexp(a[:, 1, 0], a[:, 1, 1]))
                counts = np.exp(a-log_norm[:, None, None, :]).sum(axis=-1)
                updated_trans[:, j] = transition_update(counts, trans[:, j])
        q = normalize(outside+inside[j])
        if moments:
            weights = np.exp(q)
            mass = weights.sum(axis=-1)
            updated_var[:, j] = np.maximum((weights*x[:, None, slices[j]]**2).sum(axis=-1)
                                            / np.maximum(mass, TINY), FLOOR)
            if not j:
                updated_root = mass / mass.sum(axis=1, keepdims=True)
        else:
            log_gamma.append(q)
    return ll, (updated_root, updated_trans, updated_var) if moments else log_gamma


def fit(x, slices, seed):
    """Fit both starts to each original or perturbed input, independently."""
    n_inputs = len(x)
    levels = len(slices)
    variance = np.repeat(initial_variance(x, slices), STARTS, axis=0)
    x = np.repeat(x, STARTS, axis=0)
    n = len(x)
    root = np.full((n, 2), .5)
    trans = np.full((n, levels, 2, 2), .5)
    rng = np.random.default_rng(seed)
    # Common initialization perturbation across all input probes.
    p = np.exp(0.06*rng.normal(size=2))
    root[1::2] = p/p.sum()
    q = np.exp(0.06*rng.normal(size=(levels-1, 2, 2)))
    trans[1::2, 1:] = q/q.sum(axis=1, keepdims=True)
    variance[1::2] *= np.exp(0.06*rng.normal(size=(levels, 2)))
    variance = np.maximum(variance, FLOOR)
    ll = np.full(n, -np.inf)
    relative = np.full(n, np.inf)
    iterations = np.zeros(n, dtype=np.int32)
    active = np.arange(n)
    for k in range(MAX_ITER+1):
        values, update = estep(x[active], slices, root[active], trans[active],
                              variance[active], moments=True)
        if not np.all(np.isfinite(values)):
            raise ValueError("Non-finite EM likelihood")
        if k:
            previous = ll[active]
            change = (values-previous)/np.maximum(1, np.abs(previous))
            if np.any(change < -1e-8):
                raise ValueError(f"EM likelihood decreased at iteration {k}")
            relative[active] = np.abs(change)
            iterations[active] = k
        ll[active] = values
        if k == MAX_ITER:
            break
        keep = np.ones(len(active), dtype=bool) if k < MIN_ITER else relative[active] > TOL
        active = active[keep]
        if not len(active):
            break
        root[active], trans[active], variance[active] = (par[keep] for par in update)
    winning = ll.reshape(n_inputs, STARTS).argmax(axis=1)
    return root, trans, variance, ll, iterations, relative, winning


def forecasts(x, slices, fit_result):
    root, trans, variance, _, _, _, winning = fit_result
    winners = np.arange(len(x))*STARTS+winning
    root, trans, variance = root[winners], trans[winners], variance[winners]
    ll, forest_q = estep(x, slices, root, trans, variance)
    local, forest = x.copy(), x.copy()
    kl = np.zeros_like(x)
    prior = root
    for j, (sl, full_q) in enumerate(zip(slices, forest_q)):
        if j:
            prior = np.sum(trans[:, j]*prior[:, None, :], axis=2)
        var = variance[:, j, :, None]
        band = x[:, None, sl]
        log_local = normalize(np.log(np.maximum(prior, TINY))[:, :, None] -
                              0.5*(np.log(var) + band**2/var))
        local_q = np.exp(log_local)
        tree_q = np.exp(full_q)
        attenuation = np.maximum(1-NOISE_VARIANCE/var, 0)
        local[:, sl] = (local_q*attenuation*band).sum(axis=1)
        forest[:, sl] = (tree_q*attenuation*band).sum(axis=1)
        kl[:, sl] = np.maximum((tree_q*(full_q-log_local)).sum(axis=1)/LN2, 0)
    g = kl/(kl+KL_HALF_WEIGHT_BITS)
    correction = forest-local
    values = np.stack((local, local+.25*correction, local+.5*correction,
                       local+.75*correction, forest, local+g*correction,
                       local+(1-g)*correction), axis=1)
    return values, kl, ll


def selectors(sure, likelihood):
    def pick(allowed):
        row, col = np.unravel_index(sure[:, allowed].argmin(), (len(sure), len(allowed)))
        return row, allowed[col]

    return (BASELINE, (int(likelihood.argmax()), 4), pick(UNIFORM), pick(KL))


def run_trial(trial, clean, filters):
    seed = BASE_SEED + trial
    noise_rng, probe_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    noisy = clean + noise_rng.normal(size=len(clean))
    directions = (2*probe_rng.integers(0, 2, size=(PROBE_PAIRS, len(clean)), dtype=np.int8)-1)
    inputs = np.concatenate([noisy[None], noisy+STEP*directions, noisy-STEP*directions])
    slices = detail_slices(len(clean), 7)
    shape = (len(filters), len(GATES))
    mse, residual = np.empty(shape), np.empty(shape)
    mse_scale = np.empty((*shape, 8))
    divergence = np.empty((*shape, PROBE_PAIRS))
    likelihood = np.empty(len(filters))
    post_kl = np.empty((len(filters), len(clean)))
    original_estimates = []
    models = []
    for w, (name, filter_taps) in enumerate(filters):
        observed = dwt(inputs, filter_taps, 7)
        truth = dwt(clean, filter_taps, 7)
        probe_coeffs = dwt(directions, filter_taps, 7)
        fitted = fit(observed, slices, seed+1000*(w+1))
        prediction, kl, ll = forecasts(observed, slices, fitted)
        # Orthogonality preserves the input perturbation / response inner product.
        delta = prediction[1:1+PROBE_PAIRS] - prediction[1+PROBE_PAIRS:]
        divergence[w] = np.mean(probe_coeffs[:, None, :]*delta/(2*STEP), axis=-1).T
        squared_error = (prediction[0]-truth)**2
        mse[w] = squared_error.mean(axis=-1)
        for j, sl in enumerate([slice(0, slices[0].start), *slices]):
            mse_scale[w, :, j] = squared_error[:, sl].sum(axis=-1)/len(clean)
        residual[w] = np.mean((prediction[0]-observed[0])**2, axis=-1)
        original_estimates.append(prediction[0])
        post_kl[w] = kl[0]
        likelihood[w] = ll[0]
        models.append(fitted)
        _, _, _, _, iterations, relative, chosen = fitted
        print(f"trial {trial:02d} {name:5s} | {iterations.max():4d} max iter | "
              f"{np.count_nonzero(relative>TOL):2d} capped starts | "
              f"{np.count_nonzero(chosen[1:]!=chosen[0]):2d} probe start changes", flush=True)
    sure = residual + 2*NOISE_VARIANCE*divergence.mean(axis=-1)-NOISE_VARIANCE
    choices = np.array(selectors(sure, likelihood))
    # Check sensitivity to the Monte Carlo directions without any additional fits.
    split_choices = np.array([selectors(residual + 2*NOISE_VARIANCE*divergence[:, :, ids].mean(axis=-1)
                                        - NOISE_VARIANCE, likelihood)
                              for ids in (slice(0, PROBE_PAIRS//2), slice(PROBE_PAIRS//2, PROBE_PAIRS))])
    selected_mse = mse[choices[:, 0], choices[:, 1]]
    # Check pixel-domain scoring for the selected rules.
    for (w, gate), error in zip(choices, selected_mse):
        estimate = idwt(original_estimates[w][gate], filters[w][1], 7)
        assert abs(np.mean((clean-estimate)**2)-error) < 1e-8, "Parseval or reconstruction check failed"
    names = [n for n, _ in filters]
    archive = dict(seed=seed, clean=clean, noisy=noisy, probes=directions,
                   mse=mse, mse_scale=mse_scale, residual=residual, divergence=divergence,
                   sure=sure, log_likelihood=likelihood, posterior_kl_bits=post_kl,
                   estimate_coefficients=np.array(original_estimates), choices=choices,
                   split_probe_choices=split_choices, rules=RULES, gates=GATES, wavelets=names)
    for k, name in enumerate(("root", "transition", "observed_variance", "fit_log_likelihood",
                              "iterations", "relative_ll_change", "chosen_start")):
        archive[name] = np.array([model[k] for model in models])
    temporary = OUT / f"trial_{trial:03d}.tmp.npz"
    np.savez_compressed(temporary, **archive)
    temporary.replace(OUT / f"trial_{trial:03d}.npz")
    print(f"trial {trial:02d} selected MSEs: " +
          ", ".join(f"{rule} {value:.6f}" for rule, value in zip(RULES, selected_mse)), flush=True)


def summarize(n_trials):
    rows = []
    for trial in range(1, n_trials+1):
        path = OUT / f"trial_{trial:03d}.npz"
        if not path.exists():
            break
        with np.load(path, allow_pickle=False) as r:
            pick = tuple(r["choices"].T)
            change = r["relative_ll_change"]
            w, g = r["wavelets"], r["gates"]
            rows.append(dict(trial=trial, seed=int(r["seed"]), input_mse=float(np.mean((r["noisy"]-r["clean"])**2)),
                             selected=[f"{w[i]}/{g[j]}" for i, j in r["choices"]],
                             mse=r["mse"][pick].tolist(), sure=r["sure"][pick].tolist(),
                             fixed_full_wavelet_oracle_mse=float(r["mse"][:, 4].min()),
                             search_oracle_mse=float(r["mse"].min()),
                             capped_starts=int((change>TOL).sum()),
                             capped_selected_base_fits=int(np.count_nonzero(
                                 change[r["choices"][:, 0], r["chosen_start"][r["choices"][:, 0], 0]]>TOL)),
                             selected_probe_start_changes=int(sum(
                                 np.count_nonzero(r["chosen_start"][i, 1:]!=r["chosen_start"][i, 0])
                                 for i in np.unique(r["choices"][:, 0]))),
                             split_probe_agreement=[bool(np.array_equal(
                                 r["split_probe_choices"][0, j], r["split_probe_choices"][1, j]))
                                 for j in range(len(RULES))]))
    atomic_json(OUT / "paired_trials.json", dict(rules=RULES, trials=rows))
    lines = ["Doppler paired SURE and posterior-KL pilot",
             f"{len(rows)}/{n_trials} fresh noise realizations, N=1024, seven scales, clean SD=7, noise variance=1.",
             f"{PROBE_PAIRS} symmetric end-to-end refit probes per wavelet, step {STEP:g}.",
             "Lower MSE is better. All selectors used the noisy input and known noise variance.",
             "KL gates are compared with an equally sized grid of uniform correction weights.",
             "", "trial      fixed    likelihood      SURE     SURE+KL     uniform choice       KL choice"]
    for row in rows:
        lines.append(f"{row['trial']:5d} " + " ".join(f"{x:11.6f}" for x in row["mse"]) +
                     f"   {row['selected'][2]:19s} {row['selected'][3]}")
    if rows:
        error = np.array([row["mse"] for row in rows])
        lines.extend(["", "Mean MSE"])
        lines.extend(f"{rule:22s} {v:.8f}" for rule, v in zip(RULES, error.mean(axis=0)))
        for name, delta in (("Fixed minus SURE", error[:, 0]-error[:, 2]),
                            ("Fixed minus SURE+KL", error[:, 0]-error[:, 3]),
                            ("SURE minus SURE+KL", error[:, 2]-error[:, 3])):
            eps = 1e-10
            se = delta.std(ddof=1)/np.sqrt(len(delta)) if len(delta)>1 else float("nan")
            lines.append(f"{name}: mean {delta.mean():+.8f}; SE {se:.8f}; "
                         f"win/tie/loss {(delta>eps).sum()}/{(np.abs(delta)<=eps).sum()}/{(delta<-eps).sum()}")
        lines.append(f"Mean wavelet oracle MSE (full tree only): {np.mean([r['fixed_full_wavelet_oracle_mse'] for r in rows]):.8f}")
        lines.append(f"Mean search oracle MSE (all wavelets and gates): {np.mean([r['search_oracle_mse'] for r in rows]):.8f}")
        lines.append(f"Capped starts, across original and perturbation fits: {sum(row['capped_starts'] for row in rows)}")
        lines.append(f"Capped winning original fits among reported selections: {sum(row['capped_selected_base_fits'] for row in rows)}")
        split = np.array([row["split_probe_agreement"] for row in rows])
        lines.append(f"Selection agrees across disjoint half-probe sets: "
                     f"SURE {split[:, 2].sum()}/{len(rows)}, SURE+KL {split[:, 3].sum()}/{len(rows)}.")
    text = "\n".join(lines)+"\n"
    atomic_text(OUT / "report.txt", text)
    return text


def preflight(clean, filters):
    for _, f in filters:
        assert np.max(np.abs(idwt(dwt(clean, f, 7), f, 7)-clean)) < 1e-8
    # Single root plus two children, checked against all eight assignments.
    values = np.array([[0.3, -0.4, 0.2, 1.1]])
    root = np.array([[.57, .43]])
    trans = np.array([[[[.5, .5], [.5, .5]], [[.82, .34], [.18, .66]]]])
    var = np.array([[[.9, 2.4], [.6, 3.0]]])
    ll, posterior = estep(values, detail_slices(4, 2), root, trans, var)
    _, (new_root, new_trans, _) = estep(values, detail_slices(4, 2), root, trans, var, moments=True)
    z = 0.0
    exact = np.zeros((2, 3))
    counts = np.zeros((2, 2))
    for states in itertools.product((0, 1), repeat=3):
        a, b, c = states
        v = np.array([var[0, 0, a], var[0, 1, b], var[0, 1, c]])
        p = root[0, a]*trans[0, 1, b, a]*trans[0, 1, c, a]
        mass = p*np.prod(np.exp(-values[0, 1:]**2/(2*v))/np.sqrt(2*np.pi*v))
        z += mass
        exact[states, np.arange(3)] += mass
        counts[b, a] += mass
        counts[c, a] += mass
    assert np.allclose(np.exp(ll[0]), z, rtol=0, atol=1e-12)
    assert np.allclose(np.exp(np.concatenate(posterior, axis=2))[0], exact/z, rtol=0, atol=1e-12)
    assert np.allclose(new_root[0], exact[:, 0]/z, rtol=0, atol=1e-12)
    assert np.allclose(new_trans[0, 1], counts/counts.sum(axis=0), rtol=0, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    clean, filters, fixture_hash = load_fixture()
    preflight(clean, filters)
    if args.check:
        print("Rice filter round trips and exhaustive E-step checks passed.")
        return
    protocol = dict(version=1, signal="Doppler", length=1024, dwt="original Rice periodic convention",
                    scales=7, tied_trees=8, clean_sample_sd=7, noise_variance=NOISE_VARIANCE,
                    rng="NumPy Generator PCG64, separate spawned streams for noise and probes",
                    base_seed=BASE_SEED, em_starts=STARTS, em_min_iterations=MIN_ITER,
                    em_max_iterations=MAX_ITER, em_relative_tolerance=TOL,
                    root_and_transition_jitter_sd=0.06, variance_floor=FLOOR,
                    em_implementation="vectorized Python port of two-state zero-mean MATLAB forest EM",
                    baseline="sym4 full tree", rules=list(RULES), gates=list(GATES),
                    uniform_gate_indices=list(UNIFORM), kl_gate_indices=list(KL),
                    kl_definition="D_KL(tree posterior || coefficient-only posterior), log base 2",
                    kl_gate_formula="q=KL/(KL+0.1); compare q and 1-q correction weights",
                    kl_half_weight_bits=KL_HALF_WEIGHT_BITS, sure_probe_pairs=PROBE_PAIRS,
                    sure_probe_distribution="Rademacher", sure_step=STEP,
                    calibration="pilot on fresh noise; clean signal used only for scoring",
                    uncertainty="paired standard errors; no confirmatory hypothesis test",
                    wavelets={name: f.tolist() for name, f in filters},
                    wavelet_order=[name for name, _ in filters],
                    source=str(SOURCE.relative_to(HERE)), source_sha256=fixture_hash,
                    script_sha256=sha(Path(__file__).read_bytes()),
                    python=platform.python_version(), numpy=np.__version__)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Saved protocol differs. Preserve {OUT} and use a new version.")
    else:
        atomic_json(manifest, protocol)
    started = time.perf_counter()
    for trial in range(1, args.trials+1):
        if not (OUT / f"trial_{trial:03d}.npz").exists():
            run_trial(trial, clean, filters)
            summarize(args.trials)
    print(summarize(args.trials), flush=True)
    print(f"Elapsed {time.perf_counter()-started:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()

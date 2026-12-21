"""Export a trained PreFallKD student (1D-CNN) to plain C for the ESP32-S3 (or any microcontroller).

What it does
  1. loads the student checkpoint (torch if installed, otherwise a built-in reader)
  2. optionally folds the teacher's --normalize statistics into the first convolution, so the firmware feeds RAW
     sensor values (g and deg/s) and needs no normalization code
  3. folds every BatchNorm layer into the preceding convolution (inference-only)
  4. checks in numpy that the folded model gives the same outputs as the original model
  5. writes  student_weights.h  (weights + dimensions + threshold),  test_vectors.h  (inputs + expected probabilities)
     and  model_manifest.json  (exactly which checkpoint/settings were frozen)

Usage:
    python export_student.py --ckpt student_final.pt --thr 0.65 --out_dir firmware
    python export_student.py --ckpt student_final.pt --norm_from teacher_final.pt --thr 0.65     # if --normalize was used
Then, on the PC:   gcc -O2 -std=c99 -Wall -o test_student test_student.c student_infer.c -lm && ./test_student
"""
import argparse, hashlib, json, os, datetime, zipfile, pickle, io, collections
import numpy as np

EPS = 1e-5   # PyTorch BatchNorm default


# ------------------------------------------------------------------ loading
def _load_without_torch(path):
    """Minimal reader for torch .pt zip files (tensors -> numpy)."""
    DT = {'FloatStorage': np.float32, 'LongStorage': np.int64, 'DoubleStorage': np.float64, 'IntStorage': np.int32, 'BoolStorage': np.bool_}
    z = zipfile.ZipFile(path); pre = z.namelist()[0].split('/')[0]

    class St:
        def __init__(s, key, dt): s.key, s.dt = key, dt

    class T:
        def __init__(s, st, off, size, stride): s.st, s.off, s.size, s.stride = st, off, tuple(size), tuple(stride)

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == '_rebuild_tensor_v2': return lambda st, off, size, stride, *a: T(st, off, size, stride)
            if name in DT: return name
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            if mod.startswith('torch'): return lambda *a, **k: ('torch-obj', name, a)
            return super().find_class(mod, name)
        def persistent_load(self, pid): return St(pid[2], DT[pid[1]])

    def conv(o):
        if isinstance(o, T):
            raw = np.frombuffer(z.read(f'{pre}/data/{o.st.key}'), dtype=o.st.dt)
            if not o.size: return raw[o.off:o.off + 1].reshape(()).copy()
            return np.lib.stride_tricks.as_strided(raw[o.off:], shape=o.size, strides=[x * raw.itemsize for x in o.stride]).copy()
        if isinstance(o, dict): return {k: conv(v) for k, v in o.items()}
        return o
    return conv(U(io.BytesIO(z.read(f'{pre}/data.pkl'))).load())


def load_ckpt(path):
    try:
        import torch
        ck = torch.load(path, map_location='cpu')
        def to_np(o):
            if hasattr(o, 'numpy'): return o.detach().cpu().numpy()
            if isinstance(o, dict): return {k: to_np(v) for k, v in o.items()}
            return o
        return to_np(ck)
    except ImportError:
        return _load_without_torch(path)


# ------------------------------------------------------------------ model math (numpy)
def get_params(sd):
    g = lambda k: np.asarray(sd[k], dtype=np.float64)
    P = {}
    for i in (1, 2):
        P[f'W{i}'] = g(f'conv{i}.0.weight'); P[f'b{i}'] = g(f'conv{i}.0.bias')
        P[f'g{i}'], P[f'be{i}'], P[f'rm{i}'], P[f'rv{i}'] = (g(f'conv{i}.1.{n}') for n in ('weight', 'bias', 'running_mean', 'running_var'))
        P[f'a{i}'] = float(g(f'conv{i}.2.weight').reshape(-1)[0])
    P['FW1'], P['FB1'] = g('fc.0.weight'), g('fc.0.bias'); P['a3'] = float(g('fc.1.weight').reshape(-1)[0])
    P['FW2'], P['FB2'] = g('fc.2.weight'), g('fc.2.bias')
    return P


def conv_valid(x, W, b):          # x (N,Cin,L), W (Cout,Cin,K) -> (N,Cout,L-K+1)
    K = W.shape[2]; win = np.lib.stride_tricks.sliding_window_view(x, K, axis=2)       # (N,Cin,L-K+1,K)
    return np.einsum('nclk,ock->nol', win, W) + b[None, :, None]


def pool2(x): n = x.shape[2] // 2 * 2; return x[:, :, :n].reshape(x.shape[0], x.shape[1], -1, 2).max(3)
def prelu(x, a): return np.where(x >= 0, x, a * x)


def reference_forward(P, X, mean=None, std=None):
    """Original (unfused) eval-mode model. X: (N, win, C) raw windows. Returns logits (N,2)."""
    x = X.astype(np.float64)
    if mean is not None: x = (x - mean) / std
    x = x.transpose(0, 2, 1)
    for i in (1, 2):
        x = conv_valid(x, P[f'W{i}'], P[f'b{i}'])
        x = (x - P[f'rm{i}'][None, :, None]) / np.sqrt(P[f'rv{i}'][None, :, None] + EPS) * P[f'g{i}'][None, :, None] + P[f'be{i}'][None, :, None]
        x = pool2(prelu(x, P[f'a{i}']))
    h = prelu(x.reshape(len(X), -1) @ P['FW1'].T + P['FB1'], P['a3'])
    return h @ P['FW2'].T + P['FB2']


def fold(P, mean=None, std=None):
    """Fold normalization (into conv1) and BatchNorm (into each conv)."""
    F = {}
    W1, b1 = P['W1'].copy(), P['b1'].copy()
    if mean is not None:
        b1 = b1 - np.einsum('ock,c->o', W1, mean / std); W1 = W1 / std[None, :, None]
    for i, (W, b) in ((1, (W1, b1)), (2, (P['W2'], P['b2']))):
        s = P[f'g{i}'] / np.sqrt(P[f'rv{i}'] + EPS)
        F[f'W{i}'] = W * s[:, None, None]; F[f'b{i}'] = (b - P[f'rm{i}']) * s + P[f'be{i}']; F[f'a{i}'] = P[f'a{i}']
    for k in ('FW1', 'FB1', 'a3', 'FW2', 'FB2'): F[k] = P[k]
    return F


def fused_forward(F, X):
    x = X.astype(np.float64).transpose(0, 2, 1)
    for i in (1, 2): x = pool2(prelu(conv_valid(x, F[f'W{i}'], F[f'b{i}']), F[f'a{i}']))
    h = prelu(x.reshape(len(X), -1) @ F['FW1'].T + F['FB1'], F['a3'])
    return h @ F['FW2'].T + F['FB2']


def prob_fall(logits): return 1.0 / (1.0 + np.exp(-(logits[:, 1] - logits[:, 0])))


# ------------------------------------------------------------------ writing C
def clit(v):
    """C float literal: always contains '.' or 'e' (a bare '0f' is invalid C)."""
    assert np.isfinite(v), 'non-finite value in export'
    t = f'{float(np.float32(v)):.9g}'
    return (t if any(c in t for c in '.eE') else t + '.0') + 'f'


def _nest(a, indent=0):
    """Nested C initializer {{...},{...}} (avoids 'missing braces' warnings)."""
    pad = ' ' * indent
    if a.ndim == 1:
        toks = [clit(v) for v in a]; lines, cur = [], ''
        for t in toks:
            if len(cur) + len(t) > 96: lines.append(cur.rstrip()); cur = ''
            cur += t + ', '
        lines.append(cur.rstrip().rstrip(','))
        return '{' + ('\n' + pad + ' ').join(lines) + '}'
    return '{\n' + ',\n'.join(pad + ' ' + _nest(x, indent + 1) for x in a) + '\n' + pad + '}'


def arr(name, a, comment=''):
    a = np.asarray(a, dtype=np.float32); dims = ''.join(f'[{d}]' for d in a.shape)
    return f'/* {comment} */\nstatic const float {name}{dims} = {_nest(a)};\n\n'


def synth_windows(P, mean, std, n_target, win, ch, seed=0):
    """Synthetic IMU windows (no real data): gravity + noise + random 'movement' and impact-like bursts."""
    rng = np.random.default_rng(seed); out = []; tries = 0
    g = np.zeros(ch); g[1] = -0.93
    while len(out) < n_target and tries < 200:
        tries += 1; N = 400; X = np.zeros((N, win, ch), np.float32)
        t = np.linspace(0, 1, win)[None, :, None]
        sc = rng.choice([0.2, 0.5, 1, 2, 4], size=(N, 1, 1))
        X[:, :, :3] = g[None, None, :3] + sc * rng.normal(0, 0.15, (N, 1, 3)) * np.sin(2 * np.pi * rng.uniform(0.5, 4, (N, 1, 3)) * t + rng.uniform(0, 6, (N, 1, 3))) + rng.normal(0, 0.03, (N, win, 3))
        if ch > 3: X[:, :, 3:6] = sc * rng.normal(0, 25, (N, 1, 3)) * np.sin(2 * np.pi * rng.uniform(0.5, 4, (N, 1, 3)) * t + rng.uniform(0, 6, (N, 1, 3))) + rng.normal(0, 3, (N, win, 3))
        burst = rng.random(N) < 0.5; pos = rng.integers(10, win - 8, N)
        for i in np.flatnonzero(burst):
            X[i, pos[i]:pos[i] + 6, :3] += rng.normal(0, 2.0, 3) * sc[i, 0, 0]
            if ch > 3: X[i, pos[i]:pos[i] + 8, 3:6] += rng.normal(0, 150, 3) * sc[i, 0, 0]
        p = prob_fall(reference_forward(P, X, mean, std)); keep = X[(p > 0.02) & (p < 0.98)]
        out.append(keep)
        out_n = sum(len(o) for o in out)
        if out_n >= n_target: break
    X = np.concatenate(out)[:n_target]
    return X


def main(a):
    ck = load_ckpt(a.ckpt); sd = ck['model'] if 'model' in ck else ck
    P = get_params(sd)
    mean = std = None
    if a.norm_from:
        nk = load_ckpt(a.norm_from)
        if nk.get('mean') is not None: mean, std = np.asarray(nk['mean'], np.float64), np.asarray(nk['std'], np.float64)
    C1, IN, K = P['W1'].shape; C2 = P['W2'].shape[0]; H = P['FW1'].shape[0]
    L1 = a.win - K + 1; P1 = L1 // 2; L2 = P1 - K + 1; P2 = L2 // 2
    assert P['FW1'].shape[1] == C2 * P2, f"fc input {P['FW1'].shape[1]} != {C2}*{P2}: wrong --win?"
    assert mean is None or len(mean) == IN, 'normalization statistics do not match the number of input channels'
    F = fold(P, mean, std)

    # ---- verification in numpy: fused model == original model
    rng = np.random.default_rng(1)
    if a.real_npz:
        d = np.load(a.real_npz); Xr = d['te_X']; Xv = Xr[rng.choice(len(Xr), a.n_vectors, replace=False)].astype(np.float32)
        print('WARNING: test_vectors.h now contains real dataset windows - do not publish it (dataset terms).')
    else:
        Xv = synth_windows(P, mean, std, a.n_vectors, a.win, IN)
    ref, fus = reference_forward(P, Xv, mean, std), fused_forward(F, Xv)
    err = float(np.abs(ref - fus).max()); pref = prob_fall(ref)
    print(f'folded vs original model: max |logit difference| = {err:.2e} over {len(Xv)} windows')
    assert err < 1e-6, 'BatchNorm/normalization folding changed the model - do not use these weights'
    print(f'test vectors: {len(Xv)} windows, expected P(fall) range {pref.min():.3f}..{pref.max():.3f}, {int((pref >= a.thr).sum())} above threshold {a.thr}')

    os.makedirs(a.out_dir, exist_ok=True)
    macs = C1 * IN * K * L1 + C2 * C1 * K * L2 + H * C2 * P2 + 2 * H
    hdr = ['/* Generated by export_student.py - do not edit. */', '#ifndef STUDENT_WEIGHTS_H', '#define STUDENT_WEIGHTS_H', '',
           f'#define STU_WIN {a.win}', f'#define STU_IN_CH {IN}', f'#define STU_K {K}', f'#define STU_C1 {C1}', f'#define STU_L1 {L1}', f'#define STU_P1 {P1}',
           f'#define STU_C2 {C2}', f'#define STU_L2 {L2}', f'#define STU_P2 {P2}', f'#define STU_HIDDEN {H}', f'#define STU_THRESHOLD {a.thr}f', f'#define STU_MACS {macs}', '']
    body = (arr('STU_W1', F['W1'], 'conv1 weights [out][in][k], BatchNorm' + (' and input normalization' if mean is not None else '') + ' folded in') + arr('STU_B1', F['b1'], 'conv1 bias') +
            f'static const float STU_A1 = {clit(F["a1"])}; /* PReLU slope after conv1 */\n\n' +
            arr('STU_W2', F['W2'], 'conv2 weights [out][in][k], BatchNorm folded in') + arr('STU_B2', F['b2'], 'conv2 bias') +
            f'static const float STU_A2 = {clit(F["a2"])}; /* PReLU slope after conv2 */\n\n' +
            arr('STU_FW1', F['FW1'], 'fc1 weights [hidden][channel*P2 + position]') + arr('STU_FB1', F['FB1'], 'fc1 bias') +
            f'static const float STU_A3 = {clit(F["a3"])}; /* PReLU slope after fc1 */\n\n' + arr('STU_FW2', F['FW2'], 'fc2 weights [class][hidden] (class 1 = pre-impact fall)') + arr('STU_FB2', F['FB2'], 'fc2 bias'))
    open(os.path.join(a.out_dir, 'student_weights.h'), 'w').write('\n'.join(hdr) + '\n' + body + '#endif\n')
    tv = ['/* Generated by export_student.py - do not edit. Expected values come from the ORIGINAL (unfolded) model. */', '#ifndef TEST_VECTORS_H', '#define TEST_VECTORS_H',
          f'#define TV_N {len(Xv)}', '']
    tv.append(arr('TV_X', Xv, 'input windows [n][time][channel], raw units (g, deg/s)')); tv.append(arr('TV_P', pref, 'expected P(pre-impact fall)')); tv.append('#endif')
    open(os.path.join(a.out_dir, 'test_vectors.h'), 'w').write('\n'.join(tv) + '\n')
    n_params = int(sum(np.asarray(v).size for k, v in sd.items() if 'num_batches' not in k and 'running' not in k))
    man = dict(checkpoint=os.path.abspath(a.ckpt), sha256=hashlib.sha256(open(a.ckpt, 'rb').read()).hexdigest(), exported=datetime.datetime.now().isoformat(timespec='seconds'),
               architecture=dict(in_channels=IN, window=a.win, filters1=C1, filters2=C2, kernel=K, hidden=H), trainable_parameters=n_params, macs_per_inference=macs,
               weights_bytes_float32=n_params * 4, normalization_folded=mean is not None, threshold=a.thr, folding_max_logit_error=err,
               test_vectors=len(Xv), real_data_in_test_vectors=bool(a.real_npz), checkpoint_args=ck.get('args') if isinstance(ck, dict) else None)
    json.dump(man, open(os.path.join(a.out_dir, 'model_manifest.json'), 'w'), indent=1, default=str)
    import shutil                                           # copy the C sources next to the generated headers
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ('student_infer.c', 'student_infer.h', 'test_student.c'):
        src = os.path.join(here, f)
        if os.path.exists(src): shutil.copy(src, os.path.join(a.out_dir, f))
        else: print(f'WARNING: {f} not found next to export_student.py - copy it into {a.out_dir}/ yourself')
    print(f'wrote student_weights.h, test_vectors.h, model_manifest.json (and the C sources) to {a.out_dir}/  ({n_params:,} parameters, {macs:,} MACs per inference)')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, help='student checkpoint (.pt)')
    p.add_argument('--norm_from', default=None, help='teacher checkpoint with the --normalize statistics (only if normalization was used)')
    p.add_argument('--thr', type=float, required=True, help='decision threshold chosen on validation subjects (select_threshold.py)')
    p.add_argument('--win', type=int, default=50)
    p.add_argument('--out_dir', default='firmware')
    p.add_argument('--n_vectors', type=int, default=200)
    p.add_argument('--real_npz', default=None, help='optional: take test windows from a windows file (do NOT publish the result)')
    main(p.parse_args())

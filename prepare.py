"""prepare.py SHARD N_TRAIN N_TEST: watermark real speech, edit it, cache front-end features (50 frames/s)."""
import io, sys, time, warnings, numpy as np, torch, torch.nn.functional as F, soundfile as sf, pyarrow.parquet as pq
from audioseal import AudioSeal
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
sh, ntr, nte = map(int, sys.argv[1:4]); SR, T = 16000, 160000; g = torch.Generator().manual_seed(100 + sh)
gen = AudioSeal.load_generator('audioseal_wm_16bits').eval(); det = AudioSeal.load_detector('audioseal_detector_16bits').eval()
seq = det.detector[0].encoder.model if hasattr(det.detector[0], 'encoder') else det.detector[0].model
front = seq[:[i for i, m in enumerate(seq) if 'LSTM' in type(m).__name__][0]]

def speech(path, n, off, stride):
    rows = [(a['bytes'], s) for a, s in zip(*[pq.read_table(path, columns=[c])[c].to_pylist() for c in ('audio', 'speaker_id')])]
    out, spk = [], set(); order = np.random.default_rng(0).permutation(len(rows))[off::stride]
    for i in order:
        w, sr = sf.read(io.BytesIO(rows[i][0]), dtype='float32')
        if sr == SR and len(w) >= T: out.append(torch.from_numpy(w[:T].copy())); spk.add(rows[i][1])
        if len(out) == n: break
    assert len(out) == n, len(out); return torch.stack(out)[:, None], spk
def masks(n):                                   # per 10 s: 1/4 clean, 1/4 fully marked, 1/2 one marked segment of 0.3-8 s
    m = torch.zeros(n, 500)
    for j in range(n):
        c = torch.randint(0, 4, (1,), generator=g).item()
        if c == 1: m[j] = 1
        elif c > 1: L = torch.randint(15, 400, (1,), generator=g).item(); s = torch.randint(0, 500 - L, (1,), generator=g).item(); m[j, s:s + L] = 1
    return m
def mark(x):
    with torch.no_grad(): return torch.cat([gen.get_watermark(b, message=torch.randint(0, 2, (len(b), 16), generator=g)) for b in x.split(2)])
def noise(y, snr, pink=False):
    e = torch.randn(y.shape, generator=g)
    if pink:
        f = torch.fft.rfft(e); k = torch.arange(f.shape[-1]).float().clamp(min=1); e = torch.fft.irfft(f / k.sqrt(), n=y.shape[-1])
    return y + e * (y.pow(2).mean(-1, keepdim=True) * 10 ** (-snr / 10) / e.pow(2).mean(-1, keepdim=True)).sqrt()
def lowpass(y): return F.avg_pool1d(y, 5, 1, 2, count_include_pad=False)
def echo(y): return y + .4 * F.pad(y, (1600, 0))[..., :y.shape[-1]]
def mp3(y):
    out = []
    for a in y[:, 0].numpy():
        b = io.BytesIO(); sf.write(b, a, SR, format='MP3', compression_level=.9); b.seek(0); z = sf.read(b, dtype='float32')[0]
        z = np.pad(z, (0, 4000))[:len(a) + 4000]; n = 1 << 19                       # undo codec delay by cross-correlation
        lag = int(np.argmax(np.fft.irfft(np.fft.rfft(z, n) * np.conj(np.fft.rfft(a, n)), n)[:4000])); out.append(torch.from_numpy(z[lag:lag + len(a)].copy()))
    return torch.stack(out)[:, None]
SEEN = {'clean': lambda y: y, 'white noise 20 dB': lambda y: noise(y, 20), 'white noise 10 dB': lambda y: noise(y, 10), 'low-pass + noise 20 dB': lambda y: noise(lowpass(y), 20)}
UNSEEN = {'pink noise 10 dB': lambda y: noise(y, 10, True), 'white noise 5 dB': lambda y: noise(y, 5), 'MP3': mp3, 'echo': echo}
def feats(y, b):
    with torch.no_grad(): return torch.cat([front(c) for c in y.split(b)]).transpose(1, 2).half().numpy()

t0 = time.time(); x, spk = speech(f'data/train{sh}.parquet', ntr, 0, 1); w = mark(x); X, M = [], []
for f in SEEN.values(): m = masks(ntr); X.append(feats(f(x + w * m.repeat_interleave(320, 1)[:, None]), 4)); M.append(m.numpy())
np.save(f'data/train_x{sh}.npy', np.concatenate(X)); np.save(f'data/train_m{sh}.npy', np.concatenate(M)); print(sh, 'train', len(spk), 'speakers', f'{time.time()-t0:.0f}s', flush=True)
x, spk = speech('data/test.parquet', nte, sh, 4); w = mark(x); m = masks(nte); y = x + w * m.repeat_interleave(320, 1)[:, None]
R = {'mask': m.view(-1, 3000).numpy(), 'conds': list(SEEN) + list(UNSEEN), 'snr_wm': (10 * torch.log10(x.pow(2).mean((1, 2)) / w.pow(2).mean((1, 2)))).numpy()}
for c, f in {**SEEN, **UNSEEN}.items():
    z = f(y); R['x ' + c] = feats(z.view(-1, 1, 6 * T), 1)                         # 60 s recordings, six utterances each
np.savez(f'data/test{sh}.npz', **{k: np.array(v) for k, v in R.items()}); print(sh, 'test', len(spk), 'speakers', f'{time.time()-t0:.0f}s', flush=True)

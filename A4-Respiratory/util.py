# -- IMPORTS START --
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn import tree
from sklearn.model_selection import train_test_split
from scipy.io import wavfile
from scipy.fft import dct
from scipy.signal import spectrogram
# -- IMPORTS END --

# enable zooming into graphs
plt.rcParams['figure.figsize'] = [9, 6] # width, height in inches


# Helper function to visualize model - Do not modify
def viz_tree(dt_model,features_frames,cnames,max_depth=3):
    # Fix feature names as list
    feature_names = features_frames.columns.tolist()

    # Only the top `max_depth` levels are drawn so the boxes stay readable
    fig, ax = plt.subplots(figsize=(20,8))
    tree.plot_tree(dt_model,
                   feature_names=feature_names,
                   fontsize=8,
                   class_names=cnames,
                   filled=True,
                   max_depth=max_depth,
                   ax=ax)

    plt.title('Decision Tree')
    plt.savefig('dt.png')


#Do not modify
def load_manifest(root='./data'):
    # One row per clip: path, label, recording, symptoms
    return pd.read_csv(os.path.join(root, 'manifest.csv'))


#Do not modify
def split_recordings(manifest, test_size=0.3, random_state=42):
    # Split whole recordings (not clips): the 9 clips of one recording are always on the same side.
    recordings = sorted(manifest['recording'].unique())
    train_rec, test_rec = train_test_split(recordings, test_size=test_size, random_state=random_state)
    train = manifest[manifest['recording'].isin(train_rec)].reset_index(drop=True)
    test = manifest[manifest['recording'].isin(test_rec)].reset_index(drop=True)
    return train, test


#Do not modify
def load_clip(path):
    # 1 s clip, 16 kHz mono -> signal as floats between -1 and 1, and the sample rate
    sample_rate, signal = wavfile.read(path)
    return signal.astype(np.float32) / 32768, sample_rate


#Do not modify
def frames(signal, sample_rate, frame_sec=0.025, hop_sec=0.010):
    # Cut the signal into overlapping frames (25 ms long, every 10 ms), each multiplied by a Hamming window.
    # Returns an array of shape (number of frames, samples per frame).
    n, hop = int(frame_sec * sample_rate), int(hop_sec * sample_rate)
    count = 1 + max(len(signal) - n, 0) // hop
    idx = np.arange(n)[None, :] + hop * np.arange(count)[:, None]
    return signal[idx] * np.hamming(n)


#Do not modify
def power_spectrum(signal, sample_rate, n_fft=512):
    # Power spectrum of every frame. Returns (power of shape (frames, n_fft/2 + 1), frequencies in Hz)
    power = np.abs(np.fft.rfft(frames(signal, sample_rate), n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1 / sample_rate)
    return power, freqs


#Do not modify
def mel_filterbank(sample_rate, n_fft=512, n_mels=40):
    # Triangular filters spaced evenly on the mel scale (close together at low frequencies)
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    points = to_hz(np.linspace(0, to_mel(sample_rate / 2), n_mels + 2))
    bins = np.floor((n_fft + 1) * points / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        fb[m - 1, a:b] = (np.arange(a, b) - a) / max(b - a, 1)
        fb[m - 1, b:c] = (c - np.arange(b, c)) / max(c - b, 1)
    return fb


#Do not modify
def mfcc(signal, sample_rate, n_mfcc=13, n_mels=40, n_fft=512):
    # Mel-Frequency Cepstral Coefficients of every frame. Returns an array of shape (frames, n_mfcc).
    power, _ = power_spectrum(signal, sample_rate, n_fft)
    mel_energy = power @ mel_filterbank(sample_rate, n_fft, n_mels).T
    return dct(np.log(mel_energy + 1e-10), type=2, axis=1, norm='ortho')[:, :n_mfcc]


#Do not modify
def baseline_features(clip, sample_rate):
    # Baseline: the mean of each of the first 3 MFCCs over the clip
    means = mfcc(clip, sample_rate, n_mfcc=3).mean(axis=0)
    return pd.DataFrame([{f'mfcc{i}_mean': v for i, v in enumerate(means)}])


#Do not modify
def build_feature_table(manifest, feature_fn):
    # For every clip: load_clip -> feature_fn(clip, sample_rate). One row per clip, plus path, label, recording, symptoms.
    rows = []
    for _, row in manifest.iterrows():
        clip, sample_rate = load_clip(row['path'])
        features = feature_fn(clip, sample_rate)
        for col in ['path', 'label', 'recording', 'symptoms']:
            features[col] = row[col]
        rows.append(features)
    return pd.concat(rows, ignore_index=True)


#Do not modify
def select_recordings(table, manifest):
    # Keep only the clips of the recordings in manifest
    return table[table['recording'].isin(manifest['recording'])].reset_index(drop=True)


#Do not modify
def plot_clip(path, title='', save_path=None):
    # Waveform (top) and spectrogram (bottom) of one clip. Give save_path (e.g. 'fig1.png') to also save it as an image.
    clip, sample_rate = load_clip(path)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax1.plot(np.arange(len(clip)) / sample_rate, clip, linewidth=0.6)
    ax1.set_ylabel('amplitude')
    ax1.set_title(title or path)
    f, t, S = spectrogram(clip, fs=sample_rate, nperseg=400, noverlap=240)
    ax2.pcolormesh(t, f, 10 * np.log10(S + 1e-12), shading='auto', cmap='magma')
    ax2.set_ylabel('frequency (Hz)')
    ax2.set_xlabel('time (s)')
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight')
    plt.show()

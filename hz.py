import scipy.io.wavfile as wavfile
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from os import path
import os
from scipy.signal import spectrogram
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--input_path','-i', type=str, default='/media/hcchen/backup/ericyin/Wind-turbine/visual-mic_new/result/dic/1mspeak-end_index10999-frame_step1/combined_displacement_sound.wav')
args = parser.parse_args()

def plot_specgram_dic(sound, sampling_rate, dir, name='specgram3', max_freq=1000):
    mag = sound
    nperseg = min(len(mag), 256)
    noverlap = min(nperseg // 2, nperseg - 1)
    f, t_spec, Sxx = spectrogram(
        mag,
        fs=sampling_rate,
        window='hann',
        nperseg=nperseg,
        noverlap=noverlap,
        scaling='density'
    )

    eps = np.finfo(float).eps
    Sxx_log = 10 * np.log10(Sxx + eps)
    plt.figure(figsize=(8, 4))
    plt.pcolormesh(t_spec, f, Sxx_log, shading='gouraud', cmap='jet')
    plt.colorbar(label='Power/Frequency (dB/Hz)')
    plt.ylabel('Frequency (Hz)')
    plt.xlabel('Time (s)')
    plt.title('Displacement Spectrogram')
    plt.ylim(0, 1000)
    plt.tight_layout()
    plt.savefig(f'{dir}/{name}.png', dpi=300)
    plt.close()

def plot_specgram2(sound, sampling_rate, dir, name='specgram2', max_freq=1000):
    if sound.ndim > 1:
        sound = np.mean(sound, axis=1)
    
    plt.figure()
    plt.specgram(sound, Fs=sampling_rate, cmap=plt.get_cmap('jet'))
    plt.xlabel('Time (sec)')
    plt.ylabel('Frequency (Hz)')
    
    if max_freq is not None:
        plt.ylim(0, max_freq)
    
    plt.colorbar().set_label('PSD (dB)')
    plt.savefig(f'{dir}/{name}.png', dpi=300, bbox_inches='tight')
    print(f'Saved specgram to {dir}/{name}.png')
    plt.show()

def plot_specgram(sound, sampling_rate, dir, name='specgram', max_freq=1000):
    if sound.ndim > 1:
        sound = np.mean(sound, axis=1)
    
    f_ultra_res, t_ultra_res, Sxx_ultra_res = spectrogram(
            sound, fs=sampling_rate, nperseg=256, noverlap=128
        )

    # 限制在 0~500Hz
    freq_mask_ultra_res = f_ultra_res <= 500

    plt.figure(figsize=(14, 5))
    plt.pcolormesh(
        t_ultra_res,
        f_ultra_res[freq_mask_ultra_res],
        10 * np.log10(Sxx_ultra_res[freq_mask_ultra_res, :]),
        shading='gouraud',
        cmap='jet'
    )
    plt.ylabel('Frequency (Hz)')
    plt.xlabel('Time (sec)')
    plt.title('Ultra-High Resolution Spectrogram (Jet colormap)')
    plt.colorbar(label='Intensity (dB)')
    plt.tight_layout()
    plt.savefig(f'{dir}/{name}.png', dpi=600)
    print(f'Saved specgram to {dir}/{name}.png')

# You can specify the path to the pitch-shifted audio (default to spectral-subtracted pitched version)
input_path_specsub = args.input_path
dir,file =os.path.split(input_path_specsub)
sample_rate_specsub, data_specsub = wavfile.read(input_path_specsub)
sr =60
# 正規化成 float
if data_specsub.dtype == np.int16:
    data_specsub_float = data_specsub.astype(np.float32) / 32767.0
else:
    data_specsub_float = data_specsub.astype(np.float32)

if data_specsub_float.ndim > 1:
    data_specsub_float = np.mean(data_specsub_float, axis=1)

duration_seconds = 5
num_samples = min(len(data_specsub_float), sample_rate_specsub * duration_seconds)
data_specsub_float = data_specsub_float[:num_samples]



# 計算基本統計資訊
max_amp = np.max(data_specsub_float)
min_amp = np.min(data_specsub_float)
mean_amp = np.mean(data_specsub_float)
std_amp = np.std(data_specsub_float)

# 計算功率頻譜密度 (Power Spectral Density)
frequencies, psd = signal.welch(data_specsub_float, fs=sample_rate_specsub, nperseg=1024)

plot_specgram(data_specsub_float, sample_rate_specsub, dir, name='specgram', max_freq=1000)
plot_specgram2(data_specsub_float, sample_rate_specsub, dir, name='specgram2', max_freq=1000)
plot_specgram_dic(data_specsub_float, sample_rate_specsub, dir, name='specgram3', max_freq=1000)
# 回傳分析數據
data = {
    "sample_rate": sample_rate_specsub,
    "duration_sec": len(data_specsub_float) / sample_rate_specsub,
    "max_amplitude": float(max_amp),
    "min_amplitude": float(min_amp),
    "mean_amplitude": float(mean_amp),
    "std_amplitude": float(std_amp),
    "dominant_frequency": float(frequencies[np.argmax(psd)])
}
print(data)

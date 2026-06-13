
import numpy as np
np.complex = np.complex128
np.float = float

import matplotlib.pyplot as plt
import librosa
import librosa.display
from scipy.fft import fft, fftfreq
from scipy.signal import stft

# === 繪圖 + 存檔 ===
def plot_and_save(title, plot_func, filename):
    plt.figure(figsize=(10, 4))
    plt.grid(True)
    plot_func()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Saved: {filename}")

def plot_mel():
        #plt.grid(True)
        # === Mel Spectrogram ===
        mel_spec = librosa.feature.melspectrogram(y=y1, sr=sr1, n_fft=n_fft1, hop_length=hop_length)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        librosa.display.specshow(mel_spec_db, sr=sr1, hop_length=hop_length, n_fft=n_fft1,   x_axis='time', y_axis='mel')
        plt.colorbar(format="%+2.0f dB")

from matplotlib.ticker import FormatStrFormatter
def plot_stft():
    plt.grid(True)
    # === stft Spectrogram ===
    #plt.title()
    mesh = plt.pcolormesh(t_stft, f_stft, np.abs(Zxx), cmap='viridis'  )
    plt.colorbar(mesh , format=FormatStrFormatter('%.2f'))


if __name__ == '__main__':

    # === 參數設定 ===
    file_path = "/media/hcchen/backup/ericyin/Wind-turbine/visual-mic_new/result/wood_128p_fps1275_2906/2906_mic.wav"  # <-- 換成你的 .wav 檔路徑
    duration = 10           # 讀取前 10/5/3/2/1/0.5 秒音訊
    n_fft=1024
    hop_length = 256
    n_fft1=1024
    nper_seg= 64
    sr0 =1275  #1275/686 == video fps
    sr1 = 25600 # sound sampling rate
    #"_30_nfft_1024_hop_256_nperseg_64_sr686_sr1_25600_10s"
    file_outname = "_30_nfft_{}_hop_{}_nperseg_{}_sr{}_sr1_{}_{}s".format(n_fft,hop_length,nper_seg,sr0,sr1,duration)
    #
    # === 讀取音檔 ===
    y, sr = librosa.load(file_path, sr=sr0, duration=duration)
    y1, sr1 = librosa.load(file_path, sr=sr1, duration=duration)
    N = len(y)
    t = np.linspace(0, N / sr, N)

    # === FFT ===
    xf = fftfreq(N, d = 1 / sr)
    yf = fft(y)

    # === STFT (scipy) ===
    print("sr: >", sr )
    f_stft, t_stft, Zxx = stft(y, fs=sr, nperseg=nper_seg,nfft=n_fft)
    # === Power Spectrum ===
    power_spectrum = np.square(np.abs(yf[:N // 2]))



    # 1. Waveform
    #plt.grid( )
    #plot_and_save("Waveform", lambda: plt.plot(t, y), "waveform"+ file_outname + ".png")

    # 2. FFT Spectrum
    #plot_and_save("FFT Spectrum", lambda: plt.plot(xf[:N // 2], np.abs(yf[:N // 2])), "fft_spectrum"+ file_outname + ".png")

    # 3. STFT (scipy.signal.stft)
    plot_and_save("STFT (scipy.signal.stft)",
                  plot_stft,
                  "stft_spectrogram"+ file_outname + ".png")
    # D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    # S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    # plot_and_save("STFT Spectrogram (First 0.3 seconds)",
    #                   lambda: librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log'),
    #                   "stft_spectrogram"+ file_outname + ".png")


    # 4. Power Spectrum
    #plot_and_save("Power Spectrum", lambda: plt.plot(xf[:N // 2], power_spectrum), "power_spectrum"+ file_outname + ".png")


    # 5. Mel Spectrogram
    # plot_and_save("Mel Spectrogram (First 0.3 seconds)",
    #               lambda: librosa.display.specshow(mel_spec_db, sr=sr, hop_length=hop_length, n_fft=1024, x_axis='time', y_axis='mel'),
    #               "mel_spectrogram"+ file_outname + ".png")


    # 5. Mel Spectrogram
    plot_and_save("Mel Spectrogram", plot_mel, "mel_spectrogram"+ file_outname + ".png")


# import numpy as np
# np.complex = np.complex128
# np.float = float
#
# import matplotlib.pyplot as plt
# import librosa
# import librosa.display
# from scipy.fft import fft, fftfreq
#
# if __name__ == '__main__':
#
#     # 讀取前 0.3 秒音訊
#     file_path = "./2895.wav"  # ← 換成你的檔案路徑
#     file_outname = "5_nfft_1024_hop_256_0.3s"
#     out_Hz= 180 #N//2
#     n_fft = 1024
#     hop_length = 256
#     y, sr = librosa.load(file_path, sr=None, duration=0.3)
#
#     # 基本參數
#     N = len(y)
#     time = np.linspace(0, N / sr, N)
#     yf = fft(y)
#     xf = fftfreq(N, 1 / sr)
#
#
#     D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
#     S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
#
#     mel_spect = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
#     mel_spect_db = librosa.power_to_db(mel_spect, ref=np.max)
#
#     # 繪圖與儲存
#     def plot_and_save(title, plot_func, filename):
#         plt.figure(figsize=(10, 4))
#         plot_func()
#         plt.title(title)
#         plt.tight_layout()
#         plt.savefig(filename)
#         plt.show()
#
#     # 1. Waveform
#     plot_and_save("Waveform (First 0.3 seconds)",
#                   lambda: plt.plot(time, y),
#                   "waveform"+ file_outname + ".png")
#
#     # 2. FFT Spectrum
#     plot_and_save("FFT Spectrum (First 0.3 seconds)",
#                   lambda: plt.plot(xf[:out_Hz], np.abs(yf[:out_Hz])),
#                   "fft_spectrum"+ file_outname + ".png")
#
#     # 3. STFT Spectrogram
#     plot_and_save("STFT Spectrogram (First 0.3 seconds)",
#                   lambda: librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log'),
#                   "stft_spectrogram"+ file_outname + ".png")
#
#     # 4. Power Spectrum
#     plot_and_save("Power Spectrum (First 0.3 seconds)",#N // 2
#                   lambda: plt.plot(xf[:out_Hz], np.square(np.abs(yf[:out_Hz]))),
#                   "power_spectrum"+ file_outname + ".png")
#
#     # 5. Mel Spectrogram
#     plot_and_save("Mel Spectrogram (First 0.3 seconds)",
#                   lambda: librosa.display.specshow(mel_spect_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel'),
#                   "mel_spectrogram"+ file_outname + ".png")
#


#
# # Re-import necessary libraries after kernel reset
# import numpy as np
# np.complex = np.complex128
# np.float = float
#
# import matplotlib.pyplot as plt
# import librosa
# import librosa.display
# from scipy.fft import fft, fftfreq
#
# # Load the uploaded file again
# file_path = "/mnt/data/2895.wav"
# y, sr = librosa.load(file_path, sr=None, duration=0.5)
#
# # Basic parameters
# N = len(y)
# time = np.linspace(0, N / sr, N)
# yf = fft(y)
# xf = fftfreq(N, 1 / sr)
#
# n_fft = 1024
# hop_length = 256
# D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
# S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
#
# mel_spect = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
# mel_spect_db = librosa.power_to_db(mel_spect, ref=np.max)
#
# # Function to save and return file paths
# def plot_and_save(title, plot_func, filename):
#     plt.figure(figsize=(10, 4))
#     plot_func()
#     plt.title(title)
#     plt.tight_layout()
#     full_path = f"/mnt/data/{filename}"
#     plt.savefig(full_path)
#     plt.close()
#     return full_path
#
# # Generate and save each figure
# paths = [
#     plot_and_save("Waveform (First 0.5 seconds)", lambda: plt.plot(time, y), "waveform.png"),
#     plot_and_save("FFT Spectrum (First 0.5 seconds)", lambda: plt.plot(xf[:N // 2], np.abs(yf[:N // 2])), "fft_spectrum.png"),
#     plot_and_save("STFT Spectrogram (First 0.5 seconds)", lambda: librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log'), "stft_spectrogram.png"),
#     plot_and_save("Power Spectrum (First 0.5 seconds)", lambda: plt.plot(xf[:N // 2], np.square(np.abs(yf[:N // 2]))), "power_spectrum.png"),
#     plot_and_save("Mel Spectrogram (First 0.5 seconds)", lambda: librosa.display.specshow(mel_spect_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel'), "mel_spectrogram.png")
# ]
#
# paths

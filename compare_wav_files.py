import numpy as np
np.complex = np.complex128
np.float = float

import matplotlib.pyplot as plt
import librosa
import librosa.display
from scipy.fft import fft, fftfreq
from scipy.signal import stft, correlate
from scipy.stats import pearsonr
from matplotlib.ticker import FormatStrFormatter
import os
from pystoi import stoi

class WavComparator:
    def __init__(self, base_dir="/media/gilbert11/1Tnvme/result/vid_2025-10-12_15-02-19"):
        self.ref_path = '/media/gilbert11/1Tnvme/result/vid_2025-10-12_15-02-19/mic_vid_2025-10-12_15-02-19.wav'
        self.base_dir = base_dir
        self.files = {
            'mic': self.ref_path,
            'visual_raw': os.path.join(base_dir, 'sound_phase.wav'),
            'visual_denoised': os.path.join(base_dir, 'sound_specsub_phase.wav'),
            #'sound_specsub_bandpass_hard_150_400_phase': os.path.join(base_dir, 'sound_specsub_bandpass_hard_150_400_phase.wav'),
        }
        
        # 參數設定

        self.n_fft = 1024
        self.hop_length = 256
        self.nper_seg = 64
        self.sr0 = 3000  # video fps
        self.sr1 = 44100  # sound sampling rate calculated by sound
        self.delay = 0
        self.data = {}
        
    def load_all_files(self,delay):

        self.duration = librosa.get_duration(path=self.files['visual_raw'])
        for name, filepath in self.files.items():
            if os.path.exists(filepath):
                # print(f"load {name}: {filepath}")
                if name != 'mic':
                    y_low, sr_low = librosa.load(filepath, sr=self.sr0)
                    y_high, sr_high = librosa.load(filepath, sr=self.sr1)
                else:
                    y_low, sr_low = librosa.load(filepath, sr=self.sr0, duration=self.duration,offset=delay)
                    y_high, sr_high = librosa.load(filepath, sr=self.sr1, duration=self.duration,offset=delay)
                
                self.data[name] = {
                    'y_low': y_low,
                    'y_high': y_high,
                    'sr_low': sr_low,
                    'sr_high': sr_high,
                    't_low': np.linspace(0, len(y_low) / sr_low, len(y_low)),
                    't_high': np.linspace(0, len(y_high) / sr_high, len(y_high))
                }
            else:
                print(f"file is not exist: {filepath}")
        

    def calculate_metrics(self):
        snr = 0
        psnr = 0
        stoi_value = 0
        # 創建報告檔案
        report_file = os.path.join(self.base_dir, 'audio_comparison_report.txt')
        
        def write_both(text):
            """同時輸出到終端和檔案"""
            # print(text)
            with open(report_file, 'a', encoding='utf-8') as f:
                f.write(text + '\n')
        
        # 清空並初始化報告檔案
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("音訊檔案比較分析報告\n")
            f.write("=" * 50 + '\n')
            f.write(f"分析時間: {self.duration} 秒\n")
            f.write(f"低取樣率: {self.sr0} Hz\n")
            f.write(f"高取樣率: {self.sr1} Hz\n")
            f.write("=" * 50 + '\n\n')
        
        write_both("\n=== wav file compare ===")
        
        # 確保所有檔案都有資料
        available_files = [name for name in self.data.keys()]
        
        if len(available_files) < 2:
            write_both("需要至少兩個檔案進行比較")
            return
        
        # 計算互相關係數
        write_both("\n1. 波形相關係數 (低取樣率):")
        for i, name1 in enumerate(available_files):
            for name2 in available_files[i+1:]:
                # 確保長度相同
                min_len = min(len(self.data[name1]['y_low']), len(self.data[name2]['y_low']))
                y1 = self.data[name1]['y_low'][:min_len]
                y2 = self.data[name2]['y_low'][:min_len]
                #------------------------------------
                #scipy 內建 pearson 相關係數比較法 ，
                #兩個輸入wav檔案[y1,y2]，取樣數目為44khz,
                #輸出兩參數 ： corr [越大越相關], _  
                #------------------------------------
                corr, _ = pearsonr(y1, y2) 
                write_both(f"  {name1} vs {name2}: {corr:.4f}")
        
        # 計算能量比較
        write_both("\n2. 信號能量:")
        for name in available_files:
            energy_low = np.sum(self.data[name]['y_low']**2)
            energy_high = np.sum(self.data[name]['y_high']**2)
            write_both(f"  {name}: 低頻能量={energy_low:.4f}, 高頻能量={energy_high:.4f}")
        
        # 計算 SNR (以麥克風為參考)
        if 'mic' in available_files:
            write_both("\n3. 信噪比 (以麥克風為參考):")
            mic_signal = self.data['mic']['y_high']
            for name in available_files:
                if name != 'mic':
                    test_signal = self.data[name]['y_high']
                    min_len = min(len(mic_signal), len(test_signal))
                    
                    noise = mic_signal[:min_len] - test_signal[:min_len]
                    signal_power = np.mean(mic_signal[:min_len]**2)
                    noise_power = np.mean(noise**2)
                    
                    if noise_power > 0:
                        snr = 10 * np.log10(signal_power / noise_power)
                        write_both(f"  {name}: {snr:.2f} dB")
        
        # 計算 PSNR (以麥克風為參考)
        if 'mic' in available_files:
            write_both("\n4. PSNR - 還原率評估 (以麥克風為參考):")
            mic_signal = self.data['mic']['y_high']
            mic_max = np.max(np.abs(mic_signal))  # 信號峰值
            
            for name in available_files:
                if name != 'mic':
                    test_signal = self.data[name]['y_high']
                    min_len = min(len(mic_signal), len(test_signal))
                    
                    # 正規化到相同範圍
                    mic_norm = mic_signal[:min_len] / mic_max
                    test_norm = test_signal[:min_len] / np.max(np.abs(test_signal[:min_len]))
                    
                    # 計算 MSE
                    mse = np.mean((mic_norm - test_norm)**2)
                    
                    if mse > 0:
                        # PSNR = 10 * log10(MAX^2 / MSE)，對於正規化信號 MAX=1
                        psnr = 10 * np.log10(1.0 / mse)
                        write_both(f"  {name}: {psnr:.2f} dB")
                        
                        # 提供品質評估參考
                        if psnr > 30:
                            quality = "優秀"
                        elif psnr > 20:
                            quality = "良好"
                        elif psnr > 10:
                            quality = "尚可"
                        else:
                            quality = "較差"
                        write_both(f"    → 還原品質: {quality}")
                    else:
                        write_both(f"  {name}: 完全相同 (PSNR = ∞)")
        
        # 計算 STOI (以麥克風為參考)
        if 'mic' in available_files:
            write_both("\n5. STOI - 語音可懂度指標 (以麥克風為參考):")
            mic_signal = self.data['mic']['y_high']
            mic_sr = self.data['mic']['sr_high']
            for name in available_files:
                if name != 'mic':
                    test_signal = self.data[name]['y_high']
                    test_sr = self.data[name]['sr_high']
                    min_len = min(len(mic_signal), len(test_signal))
                    ref = mic_signal[:min_len]
                    test = test_signal[:min_len]
                    # 若取樣率不同需重採樣
                    if mic_sr != test_sr:
                        test = librosa.resample(test, orig_sr=test_sr, target_sr=mic_sr)
                    # 正規化
                    ref_norm = ref / np.max(np.abs(ref)) if np.max(np.abs(ref)) > 0 else ref
                    test_norm = test / np.max(np.abs(test)) if np.max(np.abs(test)) > 0 else test
                    try:
                        stoi_value = stoi(ref_norm, test_norm, mic_sr, extended=False)
                        write_both(f"  {name}: {stoi_value:.4f}")
                    except Exception as e:
                        write_both(f"  {name}: STOI 計算失敗 ({e})")
        
        write_both(f"\n分析完成！報告已儲存至: {report_file}")
        return snr, psnr, stoi_value
    
    def calculate_detailed_psnr(self):
        if 'mic' not in self.data:
            print("need mic file to calculate psnr")
            return
        
        # 創建詳細報告檔案
        detailed_report_file = os.path.join(self.base_dir, 'detailed_psnr_analysis.txt')
        
        def write_detailed(text):
            print(text)
            with open(detailed_report_file, 'a', encoding='utf-8') as f:
                f.write(text + '\n')
        
        # 初始化詳細報告檔案
        with open(detailed_report_file, 'w', encoding='utf-8') as f:
            f.write("詳細 PSNR 分析報告\n")
            f.write("=" * 50 + '\n')
            f.write(f"分析時間: {self.duration} 秒\n")
            f.write(f"取樣率: {self.sr1} Hz\n")
            f.write("=" * 50 + '\n\n')
        
        write_detailed("\n=== 詳細 PSNR 分析 ===")
        mic_signal = self.data['mic']['y_high']
        mic_sr = self.data['mic']['sr_high']
        
        for name in self.data.keys():
            if name != 'mic':
                test_signal = self.data[name]['y_high']
                min_len = min(len(mic_signal), len(test_signal))
                
                write_detailed(f"\n{name} vs 麥克風:")
                
                # 1. 整體 PSNR
                mic_seg = mic_signal[:min_len]
                test_seg = test_signal[:min_len]
                
                # 正規化
                mic_norm = mic_seg / np.max(np.abs(mic_seg))
                test_norm = test_seg / np.max(np.abs(test_seg))
                
                mse_total = np.mean((mic_norm - test_norm)**2)
                if mse_total > 0:
                    psnr_total = 10 * np.log10(1.0 / mse_total)
                    write_detailed(f"  整體 PSNR: {psnr_total:.2f} dB")
                
                # 2. 分頻段 PSNR
                from scipy.signal import butter, filtfilt
                
                def bandpass_filter(signal, lowcut, highcut, fs, order=4):
                    nyquist = 0.5 * fs
                    low = lowcut / nyquist
                    high = highcut / nyquist
                    b, a = butter(order, [low, high], btype='band')
                    return filtfilt(b, a, signal)
                
                freq_bands = [
                    ("低頻 (0-100 Hz)", 0, 100),
                    ("中低頻 (100-500 Hz)", 100, 500),
                    ("中高頻 (500-2000 Hz)", 500, 2000),
                    ("高頻 (2000-8000 Hz)", 2000, 8000)
                ]
                
                for band_name, low_freq, high_freq in freq_bands:
                    try:
                        # 確保頻率範圍在 Nyquist 頻率內
                        nyquist = mic_sr / 2
                        if high_freq >= nyquist:
                            high_freq = nyquist * 0.95
                        
                        if low_freq < high_freq:
                            mic_filtered = bandpass_filter(mic_seg, low_freq, high_freq, mic_sr)
                            test_filtered = bandpass_filter(test_seg, low_freq, high_freq, mic_sr)
                            
                            # 正規化
                            if np.max(np.abs(mic_filtered)) > 0 and np.max(np.abs(test_filtered)) > 0:
                                mic_filtered_norm = mic_filtered / np.max(np.abs(mic_filtered))
                                test_filtered_norm = test_filtered / np.max(np.abs(test_filtered))
                                
                                mse_band = np.mean((mic_filtered_norm - test_filtered_norm)**2)
                                if mse_band > 0:
                                    psnr_band = 10 * np.log10(1.0 / mse_band)
                                    write_detailed(f"  {band_name}: {psnr_band:.2f} dB")
                    except Exception as e:
                        write_detailed(f"  {band_name}: 計算失敗")
                
                # 3. 時段 PSNR（分析時間穩定性）
                segment_duration = 1.0  # 1秒片段
                segment_samples = int(segment_duration * mic_sr)
                num_segments = min_len // segment_samples
                
                if num_segments > 1:
                    write_detailed(f"  時段穩定性分析 (每段 {segment_duration} 秒):")
                    psnr_segments = []
                    
                    for i in range(num_segments):
                        start_idx = i * segment_samples
                        end_idx = start_idx + segment_samples
                        
                        mic_segment = mic_seg[start_idx:end_idx]
                        test_segment = test_seg[start_idx:end_idx]
                        
                        # 正規化
                        if np.max(np.abs(mic_segment)) > 0 and np.max(np.abs(test_segment)) > 0:
                            mic_segment_norm = mic_segment / np.max(np.abs(mic_segment))
                            test_segment_norm = test_segment / np.max(np.abs(test_segment))
                            
                            mse_segment = np.mean((mic_segment_norm - test_segment_norm)**2)
                            if mse_segment > 0:
                                psnr_segment = 10 * np.log10(1.0 / mse_segment)
                                psnr_segments.append(psnr_segment)
                    
                    if psnr_segments:
                        write_detailed(f"    平均: {np.mean(psnr_segments):.2f} dB")
                        write_detailed(f"    標準差: {np.std(psnr_segments):.2f} dB")
                        write_detailed(f"    最小值: {np.min(psnr_segments):.2f} dB")
                        write_detailed(f"    最大值: {np.max(psnr_segments):.2f} dB")
        
    def plot_comparison_waveforms(self):
        fig, axes = plt.subplots(len(self.data), 1, figsize=(12, 3*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
            
        for i, (name, data) in enumerate(self.data.items()):
            axes[i].plot(data['t_high'], data['y_high'])
            axes[i].set_title(f'Waveform - {name}')
            axes[i].set_xlabel('Time (s)')
            axes[i].set_ylabel('Amplitude')
            axes[i].grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'comparison_waveforms.png'), dpi=300)
        plt.show()
        print("已儲存: comparison_waveforms.png")
    
    def plot_comparison_spectrograms(self):
        fig, axes = plt.subplots(len(self.data), 1, figsize=(12, 4*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
            
        for i, (name, data) in enumerate(self.data.items()):
            # 計算 STFT
            f_stft, t_stft, Zxx = stft(data['y_low'], fs=data['sr_low'], 
                                     nperseg=self.nper_seg, nfft=self.n_fft)
            
            mesh = axes[i].pcolormesh(t_stft, f_stft, np.abs(Zxx), cmap='viridis')
            axes[i].set_title(f'STFT Spectrogram - {name}')
            axes[i].set_xlabel('Time (s)')
            axes[i].set_ylabel('Frequency (Hz)')
            plt.colorbar(mesh, ax=axes[i], format=FormatStrFormatter('%.2f'))
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'comparison_spectrograms.png'), dpi=300)
        plt.show()
        print("已儲存: comparison_spectrograms.png")
    
    def plot_comparison_mel_spectrograms(self):
        fig, axes = plt.subplots(len(self.data), 1, figsize=(12, 4*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
            
        for i, (name, data) in enumerate(self.data.items()):
            # 計算梅爾頻譜
            mel_spec = librosa.feature.melspectrogram(y=data['y_high'], sr=data['sr_high'], 
                                                    n_fft=self.n_fft, hop_length=self.hop_length)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            librosa.display.specshow(mel_spec_db, sr=data['sr_high'], hop_length=self.hop_length,
                                   x_axis='time', y_axis='mel', ax=axes[i])
            axes[i].set_title(f'Mel Spectrogram - {name}')
            axes[i].set_ylim(0, 1000)
            plt.colorbar(axes[i].collections[0], ax=axes[i], format="%+2.0f dB")
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'comparison_mel_spectrograms.png'), dpi=300)
        plt.show()
        print("已儲存: comparison_mel_spectrograms.png")

    def plot_specgram(self):
        # 調整為方形比例，每個子圖的寬高比為 1:1
        fig, axes = plt.subplots(len(self.data), 1, figsize=(12, 12*len(self.data)))
        if len(self.data) == 1:
            axes = [axes]
        for i, (name, data) in enumerate(self.data.items()):
            axes[i].specgram(data['y_low'], Fs=data['sr_low'], cmap=plt.get_cmap('jet'))
            axes[i].set_xlabel('Time (sec)')
            axes[i].set_ylabel('Frequency (Hz)')
            axes[i].set_ylim(0, 1000)
            # axes[i].colorbars().set_label('PSD (dB)')
            axes[i].set_title(f'Specgram - {name}')
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'comparison_specgram.png'), dpi=300)
        plt.show()
        print("已儲存: comparison_specgram.png")

    def plot_frequency_comparison(self):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (name, data) in enumerate(self.data.items()):
            # FFT
            N = len(data['y_high'])
            yf = fft(data['y_high'])
            xf = fftfreq(N, 1 / data['sr_high'])
            
            # 只顯示正頻率部分
            positive_freq_idx = xf > 0
            freq_positive = xf[positive_freq_idx]
            magnitude_positive = np.abs(yf[positive_freq_idx])
            
            # 頻率範圍限制在 0-1500 Hz
            freq_limit = freq_positive <= 1500
            
            ax1.plot(freq_positive[freq_limit], magnitude_positive[freq_limit], 
                    label=name, color=colors[i % len(colors)], alpha=0.7)
            
            # Power spectrum
            power_spectrum = magnitude_positive**2
            ax2.semilogy(freq_positive[freq_limit], power_spectrum[freq_limit], 
                        label=name, color=colors[i % len(colors)], alpha=0.7)

        ax1.set_title('Frequency Domain Amplitude Comparison (0-1000 Hz)')
        ax1.set_xlabel('Frequency (Hz)')
        ax1.set_ylabel('Amplitude')
        ax1.legend()
        ax1.grid(True)

        ax2.set_title('Power Spectrum Comparison (0-1000 Hz)')
        ax2.set_xlabel('Frequency (Hz)')
        ax2.set_ylabel('Power (Log Scale)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'comparison_frequency_domain.png'), dpi=300)
        plt.show()
        print("已儲存: comparison_frequency_domain.png")
    
    def generate_comparison_report(self):
        print("start generating comparison report...")
        best_psnr =0
        best_snr = 0
        best_delay = 0
        # 載入檔案
        if self.delay == 0:
            for i in np.arange(2.5,4,0.01):
                self.load_all_files(i)


                if not self.data:
                    print("沒有可用的音訊檔案")
                    return
                    

                # self.calculate_detailed_psnr()
                snr, psnr, stoi_value = self.calculate_metrics()
                if snr>0:   
                    print(f"snr: {snr}, psnr: {psnr}, stoi_value: {stoi_value}, delay: {i}s")
                if(psnr>best_psnr and snr>best_snr):
                    best_psnr = psnr
                    best_snr = snr
                    best_delay = i
            print(f"best_psnr: {best_psnr}, best_snr: {best_snr}, best_delay: {best_delay}s")
        else:
            best_delay = self.delay
        # 生成圖表
        self.load_all_files(best_delay)
        self.calculate_metrics()
        self.plot_comparison_waveforms()
        self.plot_comparison_spectrograms()
        self.plot_specgram()
        self.plot_comparison_mel_spectrograms()
        self.plot_frequency_comparison()
        self.plot_combined_comparison()
        
        print(f"\n所有比較圖表已儲存到: {self.base_dir}")
    
    def plot_combined_comparison(self):
        if not self.data:
            print("no available audio files")
            return
        
        num_files = len(self.data)
        fig = plt.figure(figsize=(20, 16))
        
        gs = fig.add_gridspec(4, num_files, height_ratios=[1, 1, 1, 1], width_ratios=[1]*num_files)
        
        for i, (name, data) in enumerate(self.data.items()):
            ax = fig.add_subplot(gs[0, i])
            ax.plot(data['t_high'], data['y_high'])
            ax.set_title(f'Waveform - {name}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.grid(True)
        
        for i, (name, data) in enumerate(self.data.items()):
            ax = fig.add_subplot(gs[1, i])
            ax.specgram(data['y_low'], Fs=data['sr_low'], cmap=plt.get_cmap('jet'))
            ax.set_xlabel('Time (sec)')
            ax.set_ylabel('Frequency (Hz)')
            ax.set_ylim(0, 1500)
            ax.set_title(f'Specgram - {name}')
            ax.set_aspect('equal', adjustable='box')
        
        for i, (name, data) in enumerate(self.data.items()):
            ax = fig.add_subplot(gs[2, i])
            f_stft, t_stft, Zxx = stft(data['y_low'], fs=data['sr_low'], 
                                     nperseg=self.nper_seg, nfft=self.n_fft)
            mesh = ax.pcolormesh(t_stft, f_stft, np.abs(Zxx), cmap='viridis')
            ax.set_title(f'STFT - {name}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Frequency (Hz)')
            plt.colorbar(mesh, ax=ax, format=FormatStrFormatter('%.2f'))
        
        for i, (name, data) in enumerate(self.data.items()):
            ax = fig.add_subplot(gs[3, i])
            mel_spec = librosa.feature.melspectrogram(y=data['y_high'], sr=data['sr_high'], 
                                                    n_fft=self.n_fft, hop_length=self.hop_length)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            librosa.display.specshow(mel_spec_db, sr=data['sr_high'], hop_length=self.hop_length,
                                   x_axis='time', y_axis='mel', ax=ax)
            ax.set_title(f'Mel Spectrogram - {name}')
            plt.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.base_dir, 'combined_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()
        print("已儲存: combined_comparison.png")

if __name__ == '__main__':
    comparator = WavComparator()
    comparator.generate_comparison_report()

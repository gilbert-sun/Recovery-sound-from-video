from argparse import ArgumentParser
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import os
from os import path, makedirs
from scipy.io import wavfile
import scipy.signal as signal
from visualmic.sound_from_video import sound_from_video
from visualmic.sound_spectral_subtraction import get_soud_spec_sub


def apply_lowpass_audio_filters(sound, sampling_rate, pass_freq=400):
  filtered_sound = sound.copy()
  nyquist = sampling_rate / 2
  cutoff_freq = pass_freq / nyquist
  if cutoff_freq < 1.0:
    sos_lowpass = signal.butter(4, cutoff_freq, btype='low', output='sos')
    filtered_sound = signal.sosfilt(sos_lowpass, filtered_sound)
    print(f"removed {pass_freq}Hz above")
  else:
    print(f"Cannot apply {pass_freq}Hz lowpass filter: frequency out of range")
  
  return filtered_sound

def apply_highpass_audio_filters(sound, sampling_rate, pass_freq=200):
  filtered_sound = sound.copy()
  nyquist = sampling_rate / 2
  cutoff_freq = pass_freq / nyquist
  if cutoff_freq < 1.0:
    sos_highpass = signal.butter(4, cutoff_freq, btype='high', output='sos')
    filtered_sound = signal.sosfilt(sos_highpass, filtered_sound)
    print(f"removed {pass_freq}Hz below")
  else:
    print(f"Cannot apply {pass_freq}Hz highpass filter: frequency out of range")
  
  return filtered_sound

def apply_bandpass_audio_filter(sound, sampling_rate, low_freq=150, high_freq=400):
  """
  Apply bandpass filter to extract sound only in the specified frequency range
  """
  filtered_sound = sound.copy()
  nyquist = sampling_rate / 2
  low_cutoff = low_freq / nyquist
  high_cutoff = high_freq / nyquist
  
  if low_cutoff < 1.0 and high_cutoff < 1.0 and low_cutoff < high_cutoff:
    sos_bandpass = signal.butter(4, [low_cutoff, high_cutoff], btype='band', output='sos')
    filtered_sound = signal.sosfilt(sos_bandpass, filtered_sound)
    print(f"Bandpass filter applied: {low_freq}-{high_freq}Hz")
  else:
    print(f"Cannot apply {low_freq}-{high_freq}Hz bandpass filter: frequency out of range or invalid")
  
  return filtered_sound

def apply_hard_cutoff_filter(sound, sampling_rate, low_freq=150, high_freq=400):
  """
  Apply hard cutoff filter by directly zeroing out unwanted frequencies in frequency domain
  """
  print(f"Hard cutoff filter applied: {low_freq}-{high_freq}Hz")
  
  # 轉換到頻域
  fft_sound = np.fft.fft(sound)
  freqs = np.fft.fftfreq(len(sound), 1/sampling_rate)
  
  mask = (np.abs(freqs) >= low_freq) & (np.abs(freqs) <= high_freq)

  fft_sound[~mask] = 0
  
  # 轉回時域
  filtered_sound = np.real(np.fft.ifft(fft_sound))
  
  return filtered_sound

def parse_args():
  parser = ArgumentParser()
  #/media/gilbert11/2Tssd_mx2000/vid_2025-09-05_09-11-54
  #/media/gilbert11/2Tssd_mx2000/vid_2025-09-05_09-35-32
  #vid_2025-09-05_08-00-44
  # parser.add_argument('-s', '--sampling-rate', help='The video frame rate', type=int, default=1275)
  parser.add_argument('-i', '--input_video', help='The path of the input video',default='/home/gilbert11/Downloads/2025-0331-makita-vaccume/2025-07-27-120fps-1080p-200m.mp4')
  parser.add_argument('-o', '--output', help='The path of the output file', default='/home/gilbert11/Downloads/2025-0331-makita-vaccume/result/2025-07-27-120fps-1080p-200m/sound.wav')
  parser.add_argument('-s', '--sampling-rate', help='The video frame rate', type=int, default=3000)
  parser.add_argument('--use-lucas-kanade', action='store_true', help='Use Lucas-Kanade algorithm instead of phase-based method')
  parser.add_argument('--window-size', type=int, default=15, help='Window size for Lucas-Kanade algorithm')
  parser.add_argument('--lowpass-freq', type=int, default=0, help='Lowpass frequency')
  parser.add_argument('--highpass-freq', type=int, default=0, help='Highpass frequency')
  parser.add_argument('--use-bandpass', action='store_true', help='Use bandpass filter (150-400Hz) instead of separate lowpass/highpass')
  parser.add_argument('--bandpass-low', type=int, default=150, help='Bandpass filter low frequency')
  parser.add_argument('--bandpass-high', type=int, default=400, help='Bandpass filter high frequency')
  parser.add_argument('--use-hard-cutoff', action='store_true', help='Use hard cutoff filter (brick-wall) instead of smooth Butterworth filter')
  
  return parser.parse_args()


def plot_specgram(sound, sampling_rate,name='specgram'):
  plt.figure()
  plt.specgram(sound, Fs=sampling_rate, cmap=plt.get_cmap('jet'))
  plt.xlabel('Time (sec)')
  plt.ylabel('Frequency (Hz)')
  plt.colorbar().set_label('PSD (dB)')
  plt.savefig(f'{name}.png', dpi=300, bbox_inches='tight')
  print(f'Saved specgram to {name}.png')
  plt.show()


if __name__ == '__main__':
  args = parse_args()

  video = cv.VideoCapture(args.input_video)
  sr = round(video.get(cv.CAP_PROP_FPS)) if args.sampling_rate is None else args.sampling_rate

  if args.use_lucas_kanade:
    method_name = "Lucas-Kanade (Fast)"
    print(f"Using {method_name} method to extract audio...")
    sound = sound_from_video(video, 1, 2, downsample_factor=1, use_lucas_kanade=True, window_size=args.window_size)
  else:
    method_name = "Phase-based"
    print(f"Using {method_name} method to extract audio...")
    sound = sound_from_video(video, 1, 2, downsample_factor=1, use_lucas_kanade=False)
  
  dir, file = path.split(args.output)
  if not path.exists(dir):
    os.makedirs(dir)
  
  if args.use_lucas_kanade:
    method_suffix = "_lk_fast"
  else:
    method_suffix = "_phase"
  
  plot_specgram(sound, sr, name=dir+f'/original_sound{method_suffix}')

  sound_int16 = (sound * 32767).astype(np.int16)
  max_amp = np.max(np.abs(sound))
  nan_count = np.isnan(sound).sum()
  inf_count = np.isinf(sound).sum()
  zero_ratio = np.mean(sound_int16 == 0)
  duration = len(sound_int16) / sr
  print(f"[CHECK] {method_name} 原始音訊: max_amp={max_amp:.6f}, nan_count={nan_count}, inf_count={inf_count}, zero_ratio={zero_ratio:.3f}, duration={duration:.3f}s")
  if nan_count > 0 or inf_count > 0:
      print("⚠️ 原始音訊包含 NaN/Inf！")
  if max_amp < 1e-3:
      print("⚠️ 原始音訊幅度過低，可能為靜音")
  if zero_ratio > 0.9:
      print("⚠️ 原始音訊大部分樣本為零，可能為靜音")
  

  output_name = args.output.replace('.wav', f'{method_suffix}.wav')
  wavfile.write(output_name, sr, sound_int16)

  sound_specsub = get_soud_spec_sub(sound)

  if args.use_bandpass:
    if args.use_hard_cutoff:
      print(f"Applying hard cutoff bandpass filter to specsub audio...")
      sound_specsub_filtered = apply_hard_cutoff_filter(sound_specsub, sr, low_freq=args.bandpass_low, high_freq=args.bandpass_high)
    else:
      print(f"Applying smooth bandpass filter to specsub audio...")
      sound_specsub_filtered = apply_bandpass_audio_filter(sound_specsub, sr, low_freq=args.bandpass_low, high_freq=args.bandpass_high)
  elif args.lowpass_freq > 0 or args.highpass_freq > 0:
    print(f"Applying lowpass and highpass filters to specsub audio...")
    sound_specsub_filtered = apply_lowpass_audio_filters(sound_specsub, sr, pass_freq=args.lowpass_freq)
    sound_specsub_filtered = apply_highpass_audio_filters(sound_specsub_filtered, sr, pass_freq=args.highpass_freq)
  else:
    sound_specsub_filtered = sound_specsub.copy()

  plot_specgram(sound_specsub, sr, name=dir+f'/spectral_subtraction{method_suffix}')
  if args.use_bandpass or (args.lowpass_freq > 0 or args.highpass_freq > 0):
    if args.use_bandpass:
      cutoff_type = '_hard' if args.use_hard_cutoff else '_smooth'
      filter_suffix = f'_bandpass{cutoff_type}_{args.bandpass_low}_{args.bandpass_high}'
    else:
      filter_suffix = f'_filtered'
    plot_specgram(sound_specsub_filtered, sr, name=dir+f'/spectral_subtraction{filter_suffix}{method_suffix}')

  f_name, f_extension = path.splitext(file)

  sound_specsub_int16 = (sound_specsub * 32767).astype(np.int16)
  if args.use_bandpass or (args.lowpass_freq > 0 or args.highpass_freq > 0):
    sound_specsub_filtered_int16 = (sound_specsub_filtered * 32767).astype(np.int16)
  
  max_amp2 = np.max(np.abs(sound_specsub))
  nan_count2 = np.isnan(sound_specsub).sum()
  inf_count2 = np.isinf(sound_specsub).sum()
  zero_ratio2 = np.mean(sound_specsub_int16 == 0)
  duration2 = len(sound_specsub_int16) / sr
  print(f"[CHECK] {method_name} specsub 音訊: max_amp={max_amp2:.6f}, nan_count={nan_count2}, inf_count={inf_count2}, zero_ratio={zero_ratio2:.3f}, duration={duration2:.3f}s")
  if nan_count2 > 0 or inf_count2 > 0:
      print("⚠️ specsub 音訊包含 NaN/Inf！")
  if max_amp2 < 1e-3:
      print("⚠️ specsub 音訊幅度過低，可能為靜音")
  if zero_ratio2 > 0.9:
      print("⚠️ specsub 大部分樣本為零，可能為靜音")
  wavfile.write(path.join(dir, f_name + f'_specsub{method_suffix}' + f_extension), sr, sound_specsub_int16)
  if args.use_bandpass or (args.lowpass_freq > 0 or args.highpass_freq > 0):
    if args.use_bandpass:
      cutoff_type = '_hard' if args.use_hard_cutoff else '_smooth'
      filter_suffix = f'_bandpass{cutoff_type}_{args.bandpass_low}_{args.bandpass_high}'
    else:
      filter_suffix = f'_filtered'
    wavfile.write(path.join(dir, f_name + f'_specsub{filter_suffix}{method_suffix}' + f_extension), sr, sound_specsub_filtered_int16)


  frequencies, psd = signal.welch(sound_specsub, fs=sr, nperseg=1024)
  
  if args.use_bandpass or (args.lowpass_freq > 0 or args.highpass_freq > 0):
    frequencies_filtered, psd_filtered = signal.welch(sound_specsub_filtered, fs=sr, nperseg=1024)
    
    print(f"Before filtering: {frequencies[np.argmax(psd)]:.1f} Hz")
    print(f"After filtering: {frequencies_filtered[np.argmax(psd_filtered)]:.1f} Hz")
    
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.semilogy(frequencies, psd, label='Before filtering', alpha=0.7)
    plt.semilogy(frequencies_filtered, psd_filtered, label='After filtering', alpha=0.7)
    if args.use_bandpass:
      cutoff_method = 'Hard Cutoff' if args.use_hard_cutoff else 'Smooth Butterworth'
      filter_type = f'{cutoff_method} Bandpass {args.bandpass_low}-{args.bandpass_high}Hz'
    else:
      filter_type = f'Lowpass {args.lowpass_freq}Hz + Highpass {args.highpass_freq}Hz'
    plt.title(f'PSD comparison - {method_name} SpecSub audio ({filter_type})')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('PSD [V**2/Hz]')
    plt.legend()
    plt.grid()
    
    plt.subplot(2, 1, 2)
    plt.semilogy(frequencies, psd)
    plt.title(f'PSD - {method_name} SpecSub audio')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('PSD [V**2/Hz]')
    plt.grid()
    
    plt.tight_layout()
    plt.savefig(f'{dir}/psd_comparison.png', dpi=300, bbox_inches='tight')
    print(f'Saved psd comparison to {dir}/psd_comparison.png')
    plt.show()

  else:
    print(f"Main frequency: {frequencies[np.argmax(psd)]:.1f} Hz")
    plt.figure(figsize=(10, 6))
    plt.semilogy(frequencies, psd)
    plt.title(f'PSD - {method_name} SpecSub audio')
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('PSD [V**2/Hz]')
    plt.grid()
    plt.savefig(f'{dir}/psd.png', dpi=300, bbox_inches='tight')
    print(f'Saved psd to {dir}/psd.png')
    plt.show()

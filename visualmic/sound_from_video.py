import cv2 as cv
import math
import numpy as np
import pyrtools as pt
from scipy import signal
import tqdm

from .sound_spectral_subtraction import get_scaled_sound


def lucas_kanade_motion_detection_fast(prev_frame, curr_frame, window_size=15):
    """
    使用 OpenCV 內建的 Lucas-Kanade 光流算法
    """
    # 確保輸入是正確的格式
    if prev_frame.dtype != np.uint8:
        prev_frame_uint8 = (prev_frame * 255).astype(np.uint8)
        curr_frame_uint8 = (curr_frame * 255).astype(np.uint8)
    else:
        prev_frame_uint8 = prev_frame
        curr_frame_uint8 = curr_frame
    
    # 使用 OpenCV 的 calcOpticalFlowPyrLK 函數
    # 首先檢測角點
    corners = cv.goodFeaturesToTrack(prev_frame_uint8, maxCorners=1000, qualityLevel=0.01, minDistance=10)
    
    if corners is None or len(corners) < 10:
        # 如果沒有足夠的角點，使用密集光流
        print("No enough corners. Using dense flow.")
        return lucas_kanade_dense_flow(prev_frame, curr_frame)
    
    # 計算光流
    next_corners, status, error = cv.calcOpticalFlowPyrLK(
        prev_frame_uint8, curr_frame_uint8, corners, None,
        winSize=(window_size, window_size),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03)
    )
    
    # 過濾有效的點
    good_old = corners[status == 1]
    good_new = next_corners[status == 1]
    
    if len(good_old) < 5:
        return lucas_kanade_dense_flow(prev_frame, curr_frame)
    
    # 計算運動向量
    motion_vectors = good_new - good_old
    
    # 創建全圖運動場
    motion_x = np.zeros_like(prev_frame, dtype=np.float64)
    motion_y = np.zeros_like(prev_frame, dtype=np.float64)
    
    # 使用插值填充整個圖像
    for i, (old, new) in enumerate(zip(good_old, good_new)):
        x, y = int(old[0]), int(old[1])
        if 0 <= x < prev_frame.shape[1] and 0 <= y < prev_frame.shape[0]:
            motion_x[y, x] = motion_vectors[i][0]
            motion_y[y, x] = motion_vectors[i][1]
    
    return motion_x, motion_y


def lucas_kanade_dense_flow(prev_frame, curr_frame):
    """
    使用 OpenCV 的 Farneback 密集光流算法（更快的替代方案）
    """
    # 確保輸入是正確的格式
    if prev_frame.dtype != np.uint8:
        prev_frame_uint8 = (prev_frame * 255).astype(np.uint8)
        curr_frame_uint8 = (curr_frame * 255).astype(np.uint8)
    else:
        prev_frame_uint8 = prev_frame
        curr_frame_uint8 = curr_frame
    
    # 使用 Farneback 算法計算密集光流
    flow = cv.calcOpticalFlowFarneback(
        prev_frame_uint8, curr_frame_uint8, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    
    # 分離 x 和 y 方向的運動
    motion_x = flow[:, :, 0]
    motion_y = flow[:, :, 1]
    
    return motion_x, motion_y



def motion_to_phase_signal(motion_x, motion_y, amplitude_weight=1.0):
    """
    將運動向量轉換為相位信號（向量化版本）
    """
    # 計算運動幅度（向量化）
    motion_magnitude = np.sqrt(motion_x**2 + motion_y**2)
    
    # 計算運動方向（作為相位）
    motion_phase = np.arctan2(motion_y, motion_x)
    
    # 結合幅度和相位
    phase_signal = motion_phase * (motion_magnitude ** amplitude_weight)
    
    return phase_signal


# This function align v1 and v2 vectors: it is the formula (4) of paper
def align_vectors(v1: np.array, v2: np.array):
  acorb = np.convolve(v1, np.flip(v2))

  maxind = np.argmax(acorb)

  shift = v2.size - maxind
  out = np.roll(v1, shift)

  return out


def sound_from_video(video: cv.VideoCapture, nscale, norientation, downsample_factor=1, use_lucas_kanade=False, window_size=15):
  """
  從影片中提取音訊信號
  
  Parameters:
  - video: 輸入影片
  - nscale: 金字塔層數
  - norientation: 方向數
  - downsample_factor: 下採樣因子
  - use_lucas_kanade: 是否使用 Lucas-Kanade 演算法
  - window_size: Lucas-Kanade 窗口大小
  """
  
  if use_lucas_kanade:
    return sound_from_video_lk(video, downsample_factor, window_size)
  
  else:
    return sound_from_video_sp(video ,nscale , norientation , downsample_factor)



def sound_from_video_lk(video: cv.VideoCapture, downsample_factor=1, window_size=15):
    """
    使用 Lucas-Kanade 演算法的音訊提取版本
    """
    nframes = int(video.get(cv.CAP_PROP_FRAME_COUNT))
    
    ret, frame = video.read()
    if not ret:
        return None
    
    if downsample_factor < 1:
        frame = cv.resize(frame, (0, 0), fx=downsample_factor, fy=downsample_factor)
    
    # 轉換為灰度圖
    prev_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    prev_gray = cv.normalize(prev_gray.astype('float'), None, 0.0, 1.0, cv.NORM_MINMAX)
    
    # 初始化信號存儲
    motion_signals = []

    flow_func = lucas_kanade_motion_detection_fast
    desc = "Processing frames with Fast Lucas-Kanade"
    
    # 處理每一幀
    pbar = tqdm.tqdm(total=nframes-1, desc=desc, unit="frame")
    
    while ret:
        ret, frame = video.read()
        if not ret:
            break
            
        pbar.update(1)
        
        if downsample_factor < 1:
            frame = cv.resize(frame, (0, 0), fx=downsample_factor, fy=downsample_factor)
        
        # 轉換為灰度圖
        curr_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        curr_gray = cv.normalize(curr_gray.astype('float'), None, 0.0, 1.0, cv.NORM_MINMAX)
        
        # 使用選擇的光流算法
        motion_x, motion_y = flow_func(prev_gray, curr_gray, window_size)
        
        # 轉換為相位信號
        phase_signal = motion_to_phase_signal(motion_x, motion_y)
        
        # 計算平均運動信號
        motion_signal = np.mean(phase_signal)
        motion_signals.append(motion_signal)
        
        # 更新前一幀
        prev_gray = curr_gray.copy()
    
    pbar.close()
    
    # 轉換為 numpy 陣列
    sound = np.array(motion_signals)
    
    # 應用高通濾波器
    sos = signal.butter(3, 0.05, btype='highpass', output='sos')
    filtered_sound = signal.sosfilt(sos, sound)
    
    # 正規化音訊
    filtered_sound = get_scaled_sound(filtered_sound)
    
    return filtered_sound

def sound_from_video_sp(video: cv.VideoCapture, nscale, norientation, downsample_factor=1):
    
    nframes = int(video.get(cv.CAP_PROP_FRAME_COUNT))

    ret, frame = video.read()

    if downsample_factor < 1:
      scaled_frame = cv.resize(frame, (0, 0), fx=downsample_factor, fy=downsample_factor)
    else:
      scaled_frame = frame

    # Converting the first frame to gray
    gray_frame = cv.cvtColor(scaled_frame, cv.COLOR_BGR2GRAY)
    norm_frame = cv.normalize(gray_frame.astype('float'), None, 0.0, 1.0, cv.NORM_MINMAX)

    first_frame = norm_frame

    # Creating StreerablePyramid of the first frame
    first_pyramid = pt.pyramids.SteerablePyramidFreq(first_frame, nscale, norientation - 1, is_complex=True)
    first_piramid = first_pyramid.pyr_coeffs

    # Creating an empty copy of pyramid bands
    signals = {b: list() for b in first_piramid.keys()}

    # Iteration over frames
    pbar = tqdm.tqdm(total=nframes, desc="Processing frames", unit="frame")
    while ret:
      pbar.update(1)
      if downsample_factor < 1:
        frame = cv.resize(frame, (0,0), fx=downsample_factor, fy=downsample_factor)

      # Creating a grey frame
      gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
      norm_frame = cv.normalize(gray_frame.astype('float'), None, 0.0, 1.0, cv.NORM_MINMAX)

      # Creating StreerablePyramid of the frame
      pyramid = pt.pyramids.SteerablePyramidFreq(norm_frame, nscale, norientation - 1, is_complex=True)

      # Can be replaced with this
      # pyramid = pt.pyramids.SteerablePyramidSpace(norm_frame, nscale, norientation - 1)

      pyramid = pyramid.pyr_coeffs

      # Making all bands positive to build the pyramide amplitude
      amp_pyramid = dict()
      for band, coeffs in pyramid.items():
        amp_pyramid[band] = np.abs(coeffs)

      # We have that np.angle return for each complex number the angle (in radiant) of the vector that the complex number form over (Real, i) space.
      # We calculate the differences of the angle of the bands between the current frame and the first frame of the image.
      # Formula (2) of the paper
      dphase_pyramid = dict()
      for band, coeffs in pyramid.items():
        first_coeffs = first_piramid[band]
        dphase_pyramid[band] = np.mod(math.pi + np.angle(coeffs) - np.angle(first_coeffs), 2 * math.pi) - math.pi

      for band in pyramid.keys():
        amp = amp_pyramid[band]
        dphase = dphase_pyramid[band]

        # Here we have the formula (3) of the paper where we compute a sigle motion signal
        sms = np.multiply(dphase, np.multiply(amp, amp))

        # Here we do the mean
        total_amp = np.sum(amp.flatten())
        signals[band].append(np.mean(sms.flatten()) / total_amp)

      ret, frame = video.read()

    # Here we do the formula (4) and (5) of the paper where we align the signals and after that we do the sum
    sound = np.zeros(nframes)
    for sig in signals.values():
      sig_aligned = align_vectors(np.array(sig), np.array(signals[(0, 0)]))  # With "residual_lowpass" same result

      sound += sig_aligned

    # b, a = signal.butter(3, 0.05, btype='highpass')
    # x = signal.lfilter(b, a, sound)

    # More stable filter
    sos = signal.butter(3, 0.05, btype='highpass', output='sos')
    filtered_sound = signal.sosfilt(sos, sound)

    filtered_sound = get_scaled_sound(filtered_sound)

    return filtered_sound

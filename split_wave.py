from pathlib import Path
import numpy as np
def read_wav(path: Path):
    if use_soundfile:
        data, sr = sf.read(str(path), always_2d=False)
        return sr, data
    else:
        sr, data = wavfile.read(str(path))
        return sr, data

def write_wav(path: Path, sr: int, data: np.ndarray):
    if use_soundfile:
        if data.dtype != np.float32:
            data = data.astype(np.float32)
        sf.write(str(path), data, sr)
    else:
        if data.dtype.kind == "f" and data.dtype != np.float32:
            data = data.astype(np.float32)
        wavfile.write(str(path), sr, data)

def split_fixed(path: Path, n_parts: int):
    sr, audio = read_wav(path)
    if audio.ndim == 1:
        audio2d = audio[:, None]
    else:
        audio2d = audio

    total_frames = audio2d.shape[0]
    target_len = int(np.ceil(total_frames / n_parts))  # 每段固定長度（幀數）
    parts = []
    base = path.stem
    ext = ".wav"

    for i in range(n_parts):
        s = i * target_len
        e = s + target_len
        chunk = audio2d[s:e]
        # 不足補靜音
        if chunk.shape[0] < target_len:
            pad = np.zeros((target_len - chunk.shape[0], audio2d.shape[1]), dtype=audio2d.dtype)
            chunk = np.vstack([chunk, pad])
        if audio.ndim == 1:
            chunk = chunk[:, 0]

        out_path = OUT_DIR / f"{base}_N{n_parts}_part{i+1}{ext}"
        write_wav(out_path, sr, chunk)
        parts.append(out_path)

    print(f"{path.name} -> 切成 {n_parts} 段，每段 {target_len/sr:.2f} 秒")
    return parts

if __name__ == '__main__':

    try:
        import soundfile as sf
        use_soundfile = True
    except ImportError:
        from scipy.io import wavfile
        use_soundfile = False

    # ==== 可修改參數 ====
    N_PARTS = 7   # 請在這裡設定要切成幾等分
    INPUT_DIR = Path("/media/gilbert11/1Tnvme/wave_data_vic_20250921_air_leak3")
    # ==================

    OUT_DIR = INPUT_DIR / f"splits_{N_PARTS}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 處理資料夾中的所有 WAV
    for wav in INPUT_DIR.glob("*.wav"):
        split_fixed(wav, N_PARTS)

    print(f"所有檔案已輸出到 {OUT_DIR}")



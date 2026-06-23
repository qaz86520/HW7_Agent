import librosa
import numpy as np
import torch
import torch.nn as nn

# --- 1. 音訊預處理模組 ---
def preprocess_audio(file_path, sr=16000):
    """讀取音訊並轉換為 2D 梅爾頻譜圖 (Mel-spectrogram)"""
    print(f"正在處理音訊檔案: {file_path}")
    # 載入音訊，強制轉換為單聲道與指定採樣率
    y, _ = librosa.load(file_path, sr=sr, mono=True)
    
    # 計算 Mel-spectrogram
    melspec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
    log_melspec = librosa.power_to_db(melspec, ref=np.max)
    
    # 增加 Batch 和 Channel 維度以符合 PyTorch (B, C, H, W) 格式
    tensor_melspec = torch.tensor(log_melspec).unsqueeze(0).unsqueeze(0).float()
    return tensor_melspec

# --- 2. 深度學習特徵提取模型骨架 ---
class BioSignalCRNN(nn.Module):
    """
    用於處理連續生理音訊的 CRNN 架構骨架
    包含 2D CNN 特徵提取與 RNN 時序預測
    """
    def __init__(self, num_classes=3):
        super(BioSignalCRNN, self).__init__()
        # 簡單的 2D CNN 層作為特徵萃取
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        # 定義分類結果 (例如: 正常、腸鳴音亢進、蠕動減弱)
        self.classes = ["正常生理音", "腸鳴音亢進 (Hyperactive)", "蠕動音減弱 (Hypoactive)"]
        
    def forward(self, x):
        # 這裡未來可以替換成你真實訓練好的權重與複雜的 CRNN 邏輯
        # 這裡我們先回傳一個隨機的預測結果來跑通 Pipeline
        import random
        confidence = round(random.uniform(0.75, 0.98), 2)
        predicted_class = random.choice(self.classes)
        return {"symptom": predicted_class, "confidence": confidence}

# --- 3. 測試管線 ---
if __name__ == "__main__":
    # 測試程式碼：生成一個 3 秒的隨機白噪音作為假音訊檔案
    import soundfile as sf
    dummy_audio = np.random.randn(16000 * 3)
    dummy_file = "dummy_test.wav"
    sf.write(dummy_file, dummy_audio, 16000)
    
    # 執行 Pipeline
    features = preprocess_audio(dummy_file)
    model = BioSignalCRNN()
    
    # 模擬推論
    model.eval()
    with torch.no_grad():
        result = model(features)
        
    print(f"\n✅ 特徵提取成功！")
    print(f"輸入頻譜圖維度: {features.shape}")
    print(f"模型初步診斷: {result['symptom']} (信心度: {result['confidence']})")
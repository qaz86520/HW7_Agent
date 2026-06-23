# 🩺 多模態生理音訊診斷助理 (Agent-Driven Audio-to-Text LLM)

## 專題概述
本專題為「深度生成模型」課程之期末專案，旨在開發一套能處理連續生理音訊並自動生成臨床輔助診斷報告的 AI 系統。本專案採 Agentic Workflow 開發，完美結合 **音訊特徵提取 (PyTorch)** 與 **本地端大型語言模型推論 (Ollama + Gemma 3)**。

## 系統架構 (System Architecture)
本系統採模組化設計，包含三大核心：
1. **音訊處理管線 (Audio Pipeline):** 使用 `librosa` 進行特徵轉換 (Mel-spectrogram)，並透過 PyTorch 搭建之 CNN 架構輸出特徵分類與信心度。
2. **大語言模型推理 (LLM Backend):** 透過本機端 `Ollama` 部署開源模型 `Gemma 3`，確保資料隱私並最大化利用 GPU 算力進行 Prompt 推論。
3. **互動式介面 (Web UI):** 使用 `Gradio` 封裝，實現流式 (Streaming) 報告生成效果。

## 本地端執行步驟 (How to Run)
1. **建立環境:**
   ```bash
   conda create -n hw7_agent python=3.10
   conda activate hw7_agent
   pip install -r requirements.txt

```

2. **啟動 LLM 後端引擎:**
安裝 Ollama 並於終端機執行：
```bash
ollama run gemma3

```


3. **啟動主程式 (需開啟新終端機):**
```bash
python app.py

```


4. **開啟網頁:**
開啟瀏覽器進入 `http://127.0.0.1:7861` 即可開始使用本系統。

```

---

### 💻 如果你問的是「這段 bash 程式碼要如何執行」

在你的 VS Code 終端機裡，這三行指令代表了建立這套系統環境的順序：
1. `conda create -n hw7_agent python=3.10`：請電腦幫你開一個名為 `hw7_agent` 的乾淨房間。
2. `conda activate hw7_agent`：走進這個房間。
3. `pip install -r requirements.txt`：按照清單，把所有需要的家具（套件）買齊並擺放好。

你目前已經成功把包含這份 README 的整包資料夾推送到 GitHub 上了嗎？還是需要我教你怎麼上傳？

```
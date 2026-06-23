import gradio as gr
import torch
import numpy as np
from openai import OpenAI
import time

# 引入音訊管線
from audio_pipeline import preprocess_audio, BioSignalCRNN

# --- 初始化模型與 API ---
# 1. 初始化音訊模型
print("正在載入音訊特徵提取模型...")
audio_model = BioSignalCRNN()
audio_model.eval()

# 2. 初始化 Ollama 客戶端
llm_client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama'
)

# --- 核心邏輯：音訊轉診斷報告 ---
def analyze_audio_and_generate_report(audio_path):
    # 防呆機制：若未上傳檔案，使用 yield 傳遞訊息並用 return 結束生成器
    if audio_path is None:
        yield "請上傳音訊檔案！", None
        return
    
    # 步驟 1: 音訊特徵提取
    try:
        features = preprocess_audio(audio_path)
        with torch.no_grad():
            result = audio_model(features)
        
        symptom = result['symptom']
        confidence = result['confidence']
        audio_info = f"偵測到特徵：{symptom} (信心度：{confidence * 100:.1f}%)"
    except Exception as e:
        yield f"音訊處理失敗：{e}", None
        return

    # 步驟 2: Prompt Engineering (組裝上下文)
    system_prompt = """你是一位精通生物醫學訊號分析的專業 AI 助理。
請根據音訊特徵模型提取的客觀數據，生成一份結構化的輔助診斷報告。
報告需包含以下標題：
### 1. 數據摘要
### 2. 臨床推論
### 3. 建議檢查項目
語氣需嚴謹、客觀，並在最後加上免責聲明。"""

    user_prompt = f"""請分析以下生理音訊特徵數據並生成報告：
- 音訊來源分析：{audio_info}
請依此給出醫學推論與下一步護理建議。"""

    # 步驟 3: 呼叫本地 Ollama 模型 (流式輸出)
    report_text = "### 正在生成診斷報告...\n"
    yield report_text, audio_info # Gradio 生成器，先回傳初步狀態
    
    try:
        response = llm_client.chat.completions.create(
            model="gemma3",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.3,
            stream=True # 啟用流式傳輸，讓字一個一個蹦出來
        )
        
        report_text = ""
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                report_text += chunk.choices[0].delta.content
                # 即時更新 Gradio 介面
                time.sleep(0.05) # 稍微延遲讓視覺效果更好
                yield report_text, audio_info
                
    except Exception as e:
        yield f"LLM 推理失敗：{e}\n請確認 Ollama 正在運行 (ollama run gemma3)。", audio_info

# --- Gradio 介面設計 ---
with gr.Blocks(title="多模態生理音訊診斷助理") as demo:
    gr.Markdown("# 🩺 多模態生理音訊診斷助理 (Agent-Driven)")
    gr.Markdown("本系統整合了 **PyTorch 音訊特徵管線** 與本地端 **Gemma 3 (Ollama)**，自動將生理音訊轉化為結構化臨床報告。")
    
    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(type="filepath", label="上傳生理音訊 (WAV/MP3)")
            analyze_btn = gr.Button("🧠 開始 AI 分析", variant="primary")
            audio_status = gr.Textbox(label="音訊模型初步診斷", interactive=False)
            
        with gr.Column(scale=2):
            report_output = gr.Markdown(label="LLM 診斷報告生成區")
            
    # 綁定按鈕事件
    analyze_btn.click(
        fn=analyze_audio_and_generate_report,
        inputs=[audio_input],
        outputs=[report_output, audio_status]
    )

if __name__ == "__main__":
    print("啟動 Gradio 伺服器...")
    # 將 theme 放在 launch 中，完美符合新版規範並避免佔線警告
    demo.launch(server_name="127.0.0.1", server_port=7861, share=False, theme=gr.themes.Soft())
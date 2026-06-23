from openai import OpenAI

client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama' 
)

def test_llm_connection():
    print("正在與本地端 Ollama (Gemma 3) 建立連線並發送測試請求...")
    try:
        response = client.chat.completions.create(
            model="gemma3",
            messages=[
                {"role": "system", "content": "你是一位專業的醫學訊號分析助理。"},
                {"role": "user", "content": "我偵測到一段音訊，特徵顯示有腸鳴音亢進的現象。請用一句話告訴我這可能代表什麼？"}
            ],
            temperature=0.3, 
            max_tokens=100
        )
        print("\n✅ 連線成功！模型回覆如下：")
        print("-" * 30)
        print(response.choices[0].message.content)
        print("-" * 30)
    except Exception as e:
        print(f"\n❌ 連線失敗，請檢查 Ollama 是否正在運行。錯誤訊息：{e}")

if __name__ == "__main__":
    test_llm_connection()
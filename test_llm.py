from crewai import LLM
import os
from dotenv import load_dotenv

load_dotenv()

def test():
    print("Testing Gemini LLM...")
    try:
        llm = LLM(model="ollama/qwen2.5:1.5b")
        messages = [{"role": "user", "content": "Hello, how are you?"}]
        response = llm.call(messages=messages)
        print(f"Response: {response}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test()

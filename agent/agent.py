import os
import json
import requests
from pypdf import PdfReader
from openai import OpenAI

# ========== 阿里云通义千问配置 ==========
DASHSCOPE_API_KEY = "sk-----"   
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen-plus"  

client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url=BASE_URL,
)

# 工具1：查天气
def get_weather(city: str) -> str:
    url = f"https://wttr.in/{city}?format=%C+%t+%w"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            return f"{city} 的天气：{resp.text.strip()}"
        else:
            return f"天气查询失败，HTTP {resp.status_code}"
    except Exception as e:
        return f"天气接口出错：{str(e)}"

# 工具2：读PDF
def read_pdf(file_path: str) -> str:
    if not os.path.exists(file_path):
        return f"文件不存在：{file_path}"
    try:
        reader = PdfReader(file_path)
        num_pages = min(3, len(reader.pages))
        text_parts = []
        for i in range(num_pages):
            page_text = reader.pages[i].extract_text()
            if page_text:
                text_parts.append(page_text)
        full_text = "\n".join(text_parts)
        if not full_text.strip():
            return "PDF 中未提取到文本"
        if len(full_text) > 1000:
            full_text = full_text[:1000] + "...(截断)"
        return f"PDF 前{num_pages}页内容：\n{full_text}"
    except Exception as e:
        return f"读取 PDF 失败：{str(e)}"

# 工具定义（OpenAI 格式，通义千问兼容）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的当前天气（天气状况、温度、风速）",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市英文名，例如 Beijing, Shanghai"
                    }
                },
                "required": ["city"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf",
            "description": "读取本地 PDF 文件的内容（最多前3页）",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "PDF 文件路径，例如 ./test.pdf"
                    }
                },
                "required": ["file_path"],
                "additionalProperties": False
            }
        }
    }
]

def run_agent(user_input: str):
    messages = [
        {"role": "system", "content": "你是一个有用的助手，可以调用工具查询天气或读取PDF文件。"},
        {"role": "user", "content": user_input}
    ]
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            timeout=30
        )
    except Exception as e:
        return f"API调用失败：{str(e)}"

    assistant_msg = response.choices[0].message
    messages.append(assistant_msg.model_dump())

    if assistant_msg.tool_calls:
        for tool_call in assistant_msg.tool_calls:
            func_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            if func_name == "get_weather":
                result = get_weather(args["city"])
            elif func_name == "read_pdf":
                result = read_pdf(args["file_path"])
            else:
                result = f"未知工具：{func_name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })
        final_response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            timeout=30
        )
        return final_response.choices[0].message.content
    else:
        return assistant_msg.content

if __name__ == "__main__":
    print("天气+PDF 智能代理（使用阿里云通义千问）")
    print("输入 'quit' 退出。\n")
    while True:
        user_input = input("你: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        print("🤖 代理思考中...")
        answer = run_agent(user_input)
        print(f"代理: {answer}\n")
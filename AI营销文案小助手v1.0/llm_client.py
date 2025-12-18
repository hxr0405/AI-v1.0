import os
from typing import List

from zai import ZhipuAiClient

from schemas import ChatMessage


class LLMClient:
    """
    使用智谱 AI 的免费大模型接口（ZhipuAiClient）。

    建议通过环境变量配置：
    - ZHIPU_API_KEY：你的智谱 API Key
    - ZHIPU_MODEL_NAME：模型名称，默认为 glm-4.5-flash
    """

    def __init__(self) -> None:
        # 推荐：在系统环境变量里设置 ZHIPU_API_KEY，而不是把 key 写死在代码里
        api_key = os.getenv("ZHIPU_API_KEY", "")
        self.model_name = os.getenv("ZHIPU_MODEL_NAME", "glm-4.5-flash")

        # 如果你非常确定只在本机测试，也可以在这里临时写死：
        # api_key = "你的 API Key"
        # 但请不要把真实 key 提交到代码仓库 / 公开分享。

        self.api_key = api_key
        if api_key:
            self.client = ZhipuAiClient(api_key=api_key)
        else:
            self.client = None

    async def chat(self, messages: List[ChatMessage]) -> str:
        if not self.client:
            return "【智谱 API Key 未配置，请在环境变量 ZHIPU_API_KEY 中设置你的 Key 后重试。】"

        # 智谱 SDK 当前示例是同步接口，这里直接调用同步方法；
        # 在 FastAPI 的异步视图中偶尔同步调用是可以接受的（量不大时），后续可用 run_in_threadpool 优化。
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[m.dict() for m in messages],
            thinking={
                "type": "enabled",  # 启用深度思考模式
            },
            stream=False,          # 这里用非流式，直接拿完整结果字符串
            max_tokens=4096,
            temperature=0.7,
        )

        # 非流式时，一般可以直接从 choices[0].message.content 获取完整输出
        try:
            return response.choices[0].message.content
        except Exception:
            # 如果 SDK 返回结构有差异，直接转成字符串兜底
            return str(response)



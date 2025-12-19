import os
from typing import List, Optional, Tuple

from zai import ZhipuAiClient

from schemas import ChatMessage


class LLMClient:
    """
    使用智谱 AI 的免费大模型接口（ZhipuAiClient）。

    - 启用智谱的「思考模式」（thinking），并在最终回复中展示思考过程；
    - 当前使用非流式接口获取完整结果，前端通过逐段渲染实现流式效果。
    """

    def __init__(self) -> None:
        # 推荐：在系统环境变量里设置 ZHIPU_API_KEY，而不是把 key 写死在代码里
        api_key = os.getenv("ZHIPU_API_KEY", "")
        self.model_name = os.getenv("ZHIPU_MODEL_NAME", "glm-4.5-flash")

        self.api_key = api_key
        if api_key:
            self.client = ZhipuAiClient(api_key=api_key)
        else:
            self.client = None

    async def chat(self, messages: List[ChatMessage]) -> Tuple[str, Optional[str]]:
        """
        返回 (最终回答内容, 思考过程) 二元组；思考过程可能为 None。
        """
        if not self.client:
            return "【智谱 API Key 未配置，请在环境变量 ZHIPU_API_KEY 中设置你的 Key 后重试。】", None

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

        # 尝试从返回中同时拿到「思考过程」和「最终回答」
        try:
            message = response.choices[0].message
            content = getattr(message, "content", "") or ""
            # 不同版本 SDK 中字段名称可能略有差异，这里做兼容处理
            thinking = getattr(message, "thinking", None) or getattr(
                message, "reasoning_content", None
            )

            if thinking:
                return content, str(thinking)
            return content, None
        except Exception:
            # 如果 SDK 返回结构有差异，直接转成字符串兜底（作为最终回答），不提供思考过程
            return str(response), None



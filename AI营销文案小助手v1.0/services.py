from typing import List

from schemas import ChatRequest, ChatResponse, ChatMessage, TaskType
from knowledge_base import load_knowledge_base, simple_retrieval
from llm_client import LLMClient


class MarketingAgentService:
    """
    营销文案 Agent：
    - 自动识别写作 / 优化
    - 文案撰写时检索知识库
    - 支持多轮对话（外部传入 history）
    """

    def __init__(self) -> None:
        self.llm = LLMClient()
        self.kb_chunks = load_knowledge_base()

    @staticmethod
    def decide_task_type(user_input: str, history: List[ChatMessage]) -> TaskType:
        """
        非学习版意图识别：根据输入关键词和上下文简单判断。
        你之后可以用少量标注数据训练一个分类器替代这一段逻辑。
        """
        text = (user_input or "").strip()
        text_lower = text.lower()

        # 明显优化类关键词
        optimize_keywords = [
            "优化",
            "润色",
            "改写",
            "精简",
            "提升转化",
            "更有吸引力",
            "改好一点",
            "再专业一点",
        ]

        for kw in optimize_keywords:
            if kw in text:
                return TaskType.OPTIMIZE

        # 如果上一轮 assistant 回复中已经给过一段文案，本轮又提到“再改一版”等，也视为优化
        if history:
            last_assistant = next((m for m in reversed(history) if m.role == "assistant"), None)
            if last_assistant and len(last_assistant.content) > 50 and any(
                flag in text for flag in ["再改", "再优化", "再写一版", "再来一版"]
            ):
                return TaskType.OPTIMIZE

        # 默认：视为撰写
        return TaskType.WRITE

    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        # 1. 确定任务类型：显式指定 > 自动识别
        if request.explicit_task_type is not None:
            task_type = request.explicit_task_type
        else:
            task_type = self.decide_task_type(request.user_input, request.history)

        used_snippets: List[str] = []

        system_prompt = self._build_system_prompt(task_type)

        messages: List[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            *request.history,
            ChatMessage(role="user", content=request.user_input),
        ]

        # 2. 文案撰写时可选启用知识库检索
        if task_type == TaskType.WRITE and request.enable_knowledge:
            retrieved = simple_retrieval(request.user_input, self.kb_chunks, top_k=5)
            if retrieved:
                used_snippets = [c for c, _ in retrieved]
                kb_context = "\n\n".join(
                    f"【知识片段{i+1}】{c}" for i, (c, _) in enumerate(retrieved)
                )
                messages.insert(
                    1,
                    ChatMessage(
                        role="system",
                        content=f"以下是与你写作任务相关的品牌/营销知识，请在生成文案时优先参考：\n{kb_context}",
                    ),
                )

        # 3. 调用大模型
        reply_text = await self.llm.chat(messages)

        return ChatResponse(
            reply=reply_text,
            decided_task_type=task_type,
            used_knowledge_snippets=used_snippets,
        )

    @staticmethod
    def _build_system_prompt(task_type: TaskType) -> str:
        if task_type == TaskType.WRITE:
            return (
                "你是一名资深的营销文案策划师，擅长广告文案、短视频脚本、电商详情页、私域话术等。\n"
                "当用户提出需求时，请先快速理清：目标人群、平台场景、产品卖点、期望风格；\n"
                "在输出文案时：\n"
                "1）用简洁小标题或分点结构；\n"
                "2）突出核心卖点和行动号召（Call-to-Action）；\n"
                "3）风格要贴合用户要求（如：活泼、专业、接地气、潮酷 等）。"
            )
        else:
            return (
                "你是一名资深营销编辑，擅长在保留原始信息的前提下优化文案。\n"
                "当用户给出一段原始文案时，请：\n"
                "1）保持核心信息和目标人群不变；\n"
                '2）根据需求进行“更吸引人”“更有说服力”“更高级”等风格调整；\n'
                "3）可以给出1-3个不同风格版本，使用清晰编号；\n"
                "4）如果原文存在明显问题（逻辑混乱、语病、合规风险），请先用简短说明指出，再给出优化后的版本。"
            )



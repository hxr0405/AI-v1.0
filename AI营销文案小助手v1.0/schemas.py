from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class TaskType(str, Enum):
    WRITE = "write"   # 文案撰写
    OPTIMIZE = "optimize"  # 文案优化


class ChatMessage(BaseModel):
    role: str  # "user" / "assistant" / "system"
    content: str


class ChatRequest(BaseModel):
    user_input: str = Field(..., description="用户本轮输入内容")
    history: List[ChatMessage] = Field(
        default_factory=list,
        description="历史对话，用于多轮记忆",
    )
    explicit_task_type: Optional[TaskType] = Field(
        default=None,
        description="可选：显式指定任务类型，优先级高于自动识别",
    )
    enable_knowledge: bool = Field(
        default=True,
        description="文案撰写时是否启用知识库检索",
    )


class ChatResponse(BaseModel):
    reply: str
    # 可选：大模型的思考/推理过程，用于单独展示样式
    thinking: Optional[str] = None
    decided_task_type: TaskType
    used_knowledge_snippets: List[str] = Field(
        default_factory=list,
        description="实际用于提示的大纲/片段，便于调试和评估",
    )


class EvalSample(BaseModel):
    id: str
    user_input: str
    expected_substring: str = Field(
        ...,
        description="用于计算“命中”的关键片段，只要模型输出包含该子串即视为命中",
    )


class EvalResult(BaseModel):
    total_samples: int
    hit_count: int
    accuracy: float
    average_latency_seconds: float
    request_success_rate: float



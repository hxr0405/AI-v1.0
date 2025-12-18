from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from schemas import ChatRequest, ChatResponse
from services import MarketingAgentService

app = FastAPI(title="AI 营销文案对话助手", version="1.0.0")

# 允许运行在本机/前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

agent_service = MarketingAgentService()


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    核心对话接口：
    - 自动识别是“文案撰写”还是“文案优化”
    - 可选检索知识库（用于撰写）
    - 支持多轮对话（传入 history）
    """
    result = await agent_service.handle_chat(request)
    return result


@app.get("/health")
async def health():
    """简单健康检查接口，用于可靠性监控/评测。"""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

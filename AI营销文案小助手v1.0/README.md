## 项目说明：AI 营销文案对话助手

本项目实现了一个从 0 开始的 **AI 营销文案对话助手**，包括：
- **FastAPI 后端接口**：`/chat` 支持文案撰写、文案优化、多轮对话、知识库检索；`/health` 用于健康检查与可靠性监控。
- **知识库检索**：从 `data/knowledge_base.txt` 中加载营销知识，简单相关性检索后注入到提示词。
- **评测脚本**：基于 `benchmark/benchmark_data.json` 对接口进行准确率、平均耗时、可靠性（请求成功率）的计算。
- **Streamlit 前端**：简易对话界面，支持会话记忆、任务模式选择（自动/撰写/优化）、是否启用知识库等。

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备免费文本大模型

本项目通过 `llm_client.py` 对接任意 **OpenAI-兼容 /v1/chat/completions** 接口。你可以：
- 使用自己的免费模型网关（如：本地部署、第三方免费 API 等）；
- 或者替换为你现有的 OpenAI 代理服务地址。

需要设置以下环境变量（以 PowerShell 为例）：

```powershell
$env:LLM_BASE_URL="https://你的免费模型网关"
$env:LLM_API_KEY="你的API密钥"
$env:LLM_MODEL_NAME="你的模型名称"
```

如果不设置 `LLM_API_KEY`，系统会返回一条占位文案，方便你先联调前端/后端流程。

### 3. 准备知识库

在项目根目录下创建：

```text
data/knowledge_base.txt
```

把你的：
- 品牌手册
- 过往爆款文案
- 产品卖点整理
- 目标人群画像

等内容写到这个文件中（可以是多段文本，系统会自动按空行拆成片段）。

### 4. 启动 FastAPI 后端

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

接口：
- 健康检查：`GET /health`
- 对话接口：`POST /chat`

`POST /chat` 请求体示例：

```json
{
  "user_input": "帮我写一条适合小红书的新品面膜推广文案，目标人群是25-35岁爱美女性，风格轻松有趣。",
  "history": [],
  "explicit_task_type": null,
  "enable_knowledge": true
}
```

### 5. 评测：准确率 / 处理速度 / 可靠性

#### 5.1 准备 benchmark 数据

在 `benchmark/benchmark_data.json` 中填写样本，例如：

```json
[
  {
    "id": "sample-1",
    "user_input": "帮我写一条面膜推广文案，突出“熬夜修护”和“第二天气色好”。",
    "expected_substring": "熬夜修护"
  },
  {
    "id": "sample-2",
    "user_input": "优化这段话术，让用户更愿意点进详情页：xxxx",
    "expected_substring": "详情页"
  }
]
```

- **准确率**：只要模型回复中包含 `expected_substring`，就认为该样本“命中”。
  - 准确率公式：\(\text{准确率} = \frac{\text{命中样本数}}{\text{总样本数}} \times 100\%\)
- **处理速度**：对所有样本调用 `/chat` 接口，记录请求耗时的平均值。
  - 公式：\(\text{平均耗时} = \frac{\sum \text{单次请求耗时}}{\text{请求总数}}\)
- **可靠性（近似）**：由于离线评测不方便真实统计“运行小时数”，此处采用 **请求成功率** 近似可用率：
  - 公式：\(\text{请求成功率} = \frac{\text{成功请求数}}{\text{总请求数}} \times 100\%\)
  - 可以理解为：所有评测请求中，有多少比例返回了 HTTP 200。

#### 5.2 运行评测

先确保 FastAPI 后端已在 `http://127.0.0.1:8000` 运行，然后执行：

```bash
python evaluator.py
```

控制台将打印：

- 总样本数
- 命中数
- 准确率（%）
- 平均处理耗时（秒）
- 可靠性（请求成功率，%）

你可以根据这些值来进行 prompt 调整、知识库优化或模型选择对比。

### 6. 启动 Streamlit 前端

```bash
streamlit run streamlit_app.py
```

然后在浏览器中访问控制台输出的本地地址（一般是 `http://localhost:8501`）。

前端支持：
- 多轮对话记忆（会话内保留上下文）；
- 任务模式选择：自动识别 / 只写作 / 只优化；
- 是否启用知识库；
- 如有需要，可在侧边栏修改后端 API 地址。

### 7. 后续可以扩展的方向

- 使用向量数据库（如：FAISS、Milvus、Chroma 等）替换当前简单的关键词检索；
- 使用小样本训练一个 “写作 vs 优化” 意图分类模型，替代规则判断；
- 为不同渠道（小红书、抖音、公众号、电商详情页）定制不同的 system prompt；
- 增加 A/B 测试与自动指标收集，把评测脚本接入一个可视化 dashboard。


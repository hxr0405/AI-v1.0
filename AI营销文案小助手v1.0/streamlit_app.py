import json
import os
from typing import Literal

import requests
import streamlit as st


# 默认后端地址，可以在 Streamlit 侧边栏里修改
# 优先读环境变量 API_BASE_URL，否则用本地默认值
API_BASE_URL_DEFAULT = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def init_state():
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "task_mode" not in st.session_state:
        st.session_state["task_mode"] = "auto"
    if "api_base_url" not in st.session_state:
        st.session_state["api_base_url"] = API_BASE_URL_DEFAULT


def main():
    st.set_page_config(page_title="AI 营销文案对话助手", page_icon="💡", layout="wide")
    init_state()

    st.title("AI 营销文案对话助手")
    st.caption("文案撰写 · 文案优化 · 多轮记忆")

    with st.sidebar:
        st.header("配置")
        task_mode: Literal["auto", "write", "optimize"] = st.radio(
            "任务模式",
            options=["auto", "write", "optimize"],
            format_func=lambda x: {
                "auto": "自动识别",
                "write": "只做文案撰写",
                "optimize": "只做文案优化",
            }[x],
        )
        st.session_state["task_mode"] = task_mode

        enable_knowledge = st.checkbox("启用知识库检索（仅撰写时）", value=True)

        st.markdown("---")
        st.markdown("**知识库文件**：")
        st.markdown("请将你的营销知识文件放到 `data/knowledge_base.txt` 后重启后端。")

        st.markdown("---")
        st.markdown("**API 地址**")
        api_base = st.text_input(
            "FastAPI Base URL",
            st.session_state["api_base_url"],
        )
        # 始终以最新输入为准存入 session_state，方便后续请求使用
        st.session_state["api_base_url"] = api_base or API_BASE_URL_DEFAULT

    # 对话历史展示
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 输入区域
    user_input = st.chat_input("请输入你的营销需求或需要优化的文案...")
    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 组装 history
        history_for_api = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["messages"][:-1]
        ]

        explicit_task_type = None
        if st.session_state["task_mode"] == "write":
            explicit_task_type = "write"
        elif st.session_state["task_mode"] == "optimize":
            explicit_task_type = "optimize"

        payload = {
            "user_input": user_input,
            "history": history_for_api,
            "explicit_task_type": explicit_task_type,
            "enable_knowledge": enable_knowledge,
        }

        try:
            api_base_url = st.session_state.get("api_base_url", API_BASE_URL_DEFAULT)
            resp = requests.post(f"{api_base_url}/chat", json=payload, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                reply = data.get("reply", "")
                decided = data.get("decided_task_type")

                assistant_text = reply
                if decided:
                    assistant_text = f"【当前识别任务类型：{decided}】\n\n" + assistant_text

                st.session_state["messages"].append(
                    {"role": "assistant", "content": assistant_text}
                )
                with st.chat_message("assistant"):
                    st.markdown(assistant_text)
            else:
                error_text = f"接口请求失败，状态码：{resp.status_code}，响应：{resp.text}"
                st.error(error_text)
                st.session_state["messages"].append(
                    {"role": "assistant", "content": error_text}
                )
        except Exception as e:
            error_text = f"接口请求异常：{e}"
            st.error(error_text)
            st.session_state["messages"].append(
                {"role": "assistant", "content": error_text}
            )


if __name__ == "__main__":
    main()



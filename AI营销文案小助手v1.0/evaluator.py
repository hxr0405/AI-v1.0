import json
import time
from pathlib import Path
from typing import List

import httpx

from schemas import EvalSample, EvalResult


def load_benchmark(path: Path) -> List[EvalSample]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalSample(**item) for item in data]


async def run_benchmark(
    api_base_url: str = "http://127.0.0.1:8000",
    benchmark_path: Path | None = None,
) -> EvalResult:
    """
    对 /chat 接口进行离线评测：
    - 准确性：输出中包含 expected_substring 的样本比例
    - 处理速度：所有请求平均耗时（秒）
    - 可靠性（近似）：成功请求数 / 总请求数
    """
    if benchmark_path is None:
        benchmark_path = Path("benchmark") / "benchmark_data.json"

    samples = load_benchmark(benchmark_path)
    total = len(samples)
    if total == 0:
        raise ValueError("benchmark_data 为空，请在 benchmark/benchmark_data.json 中添加样本。")

    hit_count = 0
    latencies: List[float] = []
    success_count = 0

    async with httpx.AsyncClient(base_url=api_base_url, timeout=60) as client:
        for sample in samples:
            payload = {
                "user_input": sample.user_input,
                "history": [],
                "explicit_task_type": None,
                "enable_knowledge": True,
            }
            start = time.perf_counter()
            try:
                resp = await client.post("/chat", json=payload)
                elapsed = time.perf_counter() - start
                latencies.append(elapsed)

                if resp.status_code == 200:
                    success_count += 1
                    data = resp.json()
                    reply = data.get("reply", "")
                    if sample.expected_substring in reply:
                        hit_count += 1
                else:
                    # 非 200 计入失败，但仍计入耗时
                    continue
            except Exception:
                # 请求异常也计入失败与耗时
                elapsed = time.perf_counter() - start
                latencies.append(elapsed)
                continue

    accuracy = hit_count / total * 100.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    request_success_rate = success_count / total * 100.0

    return EvalResult(
        total_samples=total,
        hit_count=hit_count,
        accuracy=accuracy,
        average_latency_seconds=avg_latency,
        request_success_rate=request_success_rate,
    )


if __name__ == "__main__":
    import asyncio

    async def main() -> None:
        result = await run_benchmark()
        print("=== Benchmark Result ===")
        print(f"总样本数: {result.total_samples}")
        print(f"命中数: {result.hit_count}")
        print(f"准确率: {result.accuracy:.2f}%")
        print(f"平均处理耗时: {result.average_latency_seconds:.3f} 秒")
        print(f\"可靠性（请求成功率）: {result.request_success_rate:.2f}%\")

    asyncio.run(main())



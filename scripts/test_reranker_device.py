from pathlib import Path
import subprocess
import time
import torch
from FlagEmbedding import FlagReranker

MODEL_DIR = Path(r"F:\AI\customer_agent\models\reranker")


def check_nvidia_smi() -> str:
    """直接调用系统驱动检测物理 NVIDIA 显卡（不依赖 PyTorch）"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).strip()
        return out if out else "未检测到 NVIDIA GPU"
    except Exception:
        return "未检测到 NVIDIA GPU 或未安装显卡驱动 (nvidia-smi 不可用)"


def main() -> None:
    print("=" * 72)
    print("一、 系统显卡与 PyTorch 环境检测")
    print("=" * 72)
    print(f"物理显卡硬件 (nvidia-smi): {check_nvidia_smi()}")
    print(f"PyTorch 版本:              {torch.__version__}")
    print(f"PyTorch 编译 CUDA 版本:    {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"PyTorch 识别显卡型号:      {torch.cuda.get_device_name(0)}")

    print("\n" + "=" * 72)
    print("二、 FlagReranker 实际加载设备与精度检测")
    print("=" * 72)
    if not MODEL_DIR.exists():
        print(f"[错误] 模型目录不存在: {MODEL_DIR}")
        return

    t0 = time.perf_counter()
    reranker = FlagReranker(str(MODEL_DIR), use_fp16=True)
    load_s = round(time.perf_counter() - t0, 2)

    declared_device = getattr(reranker, "device", "unknown")
    actual_device = "unknown"
    actual_dtype = "unknown"
    if hasattr(reranker, "model"):
        first_param = next(reranker.model.parameters())
        actual_device = str(first_param.device)
        actual_dtype = str(first_param.dtype)

    print(f"模型加载耗时:       {load_s}s")
    print(f"FlagReranker.device: {declared_device}")
    print(f"权重张量实际所在设备: {actual_device}")
    print(f"权重张量实际数据类型: {actual_dtype}")

    if torch.cuda.is_available() and "cuda" in actual_device:
        mem_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        print(f"当前已占用显存:     {mem_mb} MB")

    print("\n" + "=" * 72)
    print("三、 5 条候选切片实测推理耗时")
    print("=" * 72)
    pairs = [
        ["试用版支持奇门吗？", "试用版不支持奇门仓储对接，仅支持基础手动录单。"],
        ["试用版支持奇门吗？", "基础版按季付起步，适合初创小微电商团队。"],
        ["试用版支持奇门吗？", "专业版支持智能拆合单及多仓库存同步。"],
        ["试用版支持奇门吗？", "企业版支持私有化部署及 99.95% SLA 服务承诺。"],
        ["试用版支持奇门吗？", "发票开错抬头可在开票当月联系客服申请作废重开。"],
    ]

    # 预热 1 次消除首次图编译开销
    _ = reranker.compute_score(pairs, normalize=True)

    t_infer = time.perf_counter()
    scores = reranker.compute_score(pairs, normalize=True)
    infer_ms = round((time.perf_counter() - t_infer) * 1000, 1)

    print(f"5 条候选精排耗时: {infer_ms} ms")
    print(f"精排得分结果:     {[round(float(s), 4) for s in scores]}")
    print("=" * 72)


if __name__ == "__main__":
    main()
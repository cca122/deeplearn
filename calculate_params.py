
from main import ResNet32, SEResNet32
import torch

# 创建一个函数来计算模型的可训练参数量
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# 实例化两个模型
model_baseline = ResNet32()
model_improved = SEResNet32()

# --- 核心修改处 ---
# 1. 计算原始的、精确的参数数量 (不转换单位)
params_baseline_raw = count_parameters(model_baseline)
params_improved_raw = count_parameters(model_improved)

# 2. 计算以百万(M)为单位的、保留四位小数的参数量
params_baseline_m = params_baseline_raw / 1_000_000
params_improved_m = params_improved_raw / 1_000_000

# 3. 计算增加的参数量和增长百分比
params_increase = params_improved_raw - params_baseline_raw
percentage_increase = (params_increase / params_baseline_raw) * 100

# --- 打印更详细的结果 ---
print("--- 模型参数量精确对比 ---")
print(f"ResNet-32 (基线) 参数量: {params_baseline_raw:,} (约 {params_baseline_m:.4f} M)")
print(f"SE-ResNet-32 (改进) 参数量: {params_improved_raw:,} (约 {params_improved_m:.4f} M)")
print("-" * 30)
print(f"增加的参数数量: {params_increase:,}")
print(f"参数量增长百分比: {percentage_increase:.2f}%")
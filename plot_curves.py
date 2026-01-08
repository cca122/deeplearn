# plot_curves.py (最终升级版，支持通过命令行传入任意数量的文件)

import matplotlib.pyplot as plt
import ast  # 用于安全地将字符串转换回列表
import argparse
import os

# --- 0. 添加命令行参数解析 ---
parser = argparse.ArgumentParser(description='Plot training curves from history files.')
# 'nargs='+'' 允许我们传入一个或多个文件名
parser.add_argument('history_files', nargs='+', type=str, help='List of .txt files containing accuracy history.')
args = parser.parse_args()

# --- 1. 准备绘图 ---
plt.style.use('seaborn-v0_8-whitegrid')
plt.figure(figsize=(12, 7))

# 定义一些颜色和线条样式，以便绘制多个曲线时自动切换
colors = ['dodgerblue', 'darkorange', 'forestgreen', 'crimson', 'darkviolet']
linestyles = ['-', '--', '-.', ':']

# --- 2. 循环读取文件并绘制曲线 ---
for i, file_path in enumerate(args.history_files):
    if not os.path.exists(file_path):
        print(f"错误：文件 '{file_path}' 不存在，已跳过。")
        continue

    try:
        with open(file_path, 'r') as f:
            accuracy_history = ast.literal_eval(f.read())
        
        # 从文件名自动生成图例标签
        # 例如: 'seresnet32_acc_history.txt' -> 'seresnet32'
        label_name = os.path.basename(file_path).replace('_acc_history.txt', '').upper()
        
        epochs = range(1, len(accuracy_history) + 1)
        
        # 循环使用颜色和线条样式
        color = colors[i % len(colors)]
        linestyle = linestyles[i % len(linestyles)]
        
        plt.plot(epochs, accuracy_history, label=label_name, color=color, linestyle=linestyle, linewidth=2)
        print(f"成功加载并绘制: {file_path} (标签: {label_name})")

    except Exception as e:
        print(f"处理文件 '{file_path}' 时发生错误: {e}")

# --- 3. 美化并保存图表 ---
plt.title('不同模型的训练过程对比', fontsize=16)
plt.xlabel('训练周期 (Epoch)', fontsize=12)
plt.ylabel('验证集准确率 (%)', fontsize=12)

# 只有在成功绘制了至少一条曲线时才显示图例
if plt.gca().lines:
    plt.legend(fontsize=11)
else:
    print("没有成功绘制任何曲线，无法生成图表。")
    exit()

plt.xticks(range(0, 201, 20))
plt.yticks(range(80, 96, 2))
plt.grid(True)
plt.tight_layout()

output_filename = 'training_comparison_curve.png'
plt.savefig(output_filename, dpi=300)
print(f"\n对比曲线图已保存为 '{output_filename}'")

plt.show()
import torch
from pathlib import Path
import sys
import time
import pandas as pd
from tabulate import tabulate

# 应用补丁以支持 CBAM
try:
    from patch_ultralytics import patch_ultralytics
    patch_ultralytics()
    print("✓ CBAM 模块注册成功")
except ImportError:
    print("警告: 未找到 patch_ultralytics 模块")

from ultralytics import YOLO

def count_parameters(model):
    """
    计算模型的所有参数量（修复了 requires_grad 的过滤问题）
    """
    if hasattr(model, 'model'):
        model = model.model
    # 移除 if p.requires_grad，因为推理模型权重默认可能不求导，导致统计为0
    return sum(p.numel() for p in model.parameters()) / 1e6


def count_flops(model, input_size=(1, 3, 640, 640)):
    """
    计算模型的 FLOPs
    """
    # 确保模型在推理模式
    model.eval()
    device = next(model.parameters()).device
    input_tensor = torch.randn(input_size).to(device)
    
    try:
        from thop import profile, clever_format
        # 这里的 model 已经是 model.model 了，thop 可以直接处理
        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        flops_str, _ = clever_format([flops, params], "%.3f")
        
        # 鲁棒的数值提取逻辑
        if 'G' in str(flops_str):
            return float(str(flops_str).replace('G', ''))
        elif 'M' in str(flops_str):
            return float(str(flops_str).replace('M', '')) / 1000
        else:
            return float(str(flops_str))
    except Exception as e:
        print(f"警告: FLOPs 计算失败: {e}")
        return 0.0


def measure_inference_speed(model, device='cuda', num_runs=100, input_size=(640, 640)):
    """
    测量推理速度 FPS
    """
    model.to(device)
    model.eval()
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1]).to(device)
    
    # 预热
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    if 'cuda' in str(device):
        torch.cuda.synchronize()
    
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    
    if 'cuda' in str(device):
        torch.cuda.synchronize()
    
    fps = num_runs / (time.time() - start_time)
    return fps


def evaluate_model(model, data='coco128.yaml', device='cuda'):
    """
    评估模型精度
    """
    try:
        results = model.val(data=data, device=device, verbose=False)
        # 获取指标，如果不存在则返回 0.0
        return {
            'mAP50': getattr(results.results_dict, 'get', lambda k, d: 0.0)('metrics/mAP50(B)', 0.0),
            'mAP50-95': getattr(results.results_dict, 'get', lambda k, d: 0.0)('metrics/mAP50-95(B)', 0.0),
            'precision': getattr(results.results_dict, 'get', lambda k, d: 0.0)('metrics/precision(B)', 0.0),
            'recall': getattr(results.results_dict, 'get', lambda k, d: 0.0)('metrics/recall(B)', 0.0),
        }
    except Exception as e:
        print(f"评估失败: {e}")
        return None


def compare_models(data='coco128.yaml', device='cuda', save_results=True, results_file='comparison_results.csv'):
    print("\n" + "="*80)
    print("YOLOv8n 与 YOLOv8n-CBAM 性能对比实验")
    print("="*80 + "\n")
    
    final_data = [] # 用于存储 DataFrame 每一行

    # --- 1. 评估 Baseline ---
    print("1. 加载并评估原始 YOLOv8n 模型...")
    model_baseline = YOLO('yolov8n.pt')
    params_b = count_parameters(model_baseline)
    flops_b = count_flops(model_baseline.model)
    metrics_b = evaluate_model(model_baseline, data=data, device=device)
    fps_b = measure_inference_speed(model_baseline.model, device=device)
    
    print(f"   参数量: {params_b:.2f} M | GFLOPs: {flops_b:.2f} | FPS: {fps_b:.2f}")

    # --- 2. 评估 CBAM ---
    print("\n2. 加载并评估 YOLOv8n-CBAM 模型...")
    yaml_path = 'yolov8n-cbam.yaml'
    weight_path = 'runs/detect/yolov8n-cbam-final6/weights/best.pt'
    
    if Path(weight_path).exists():
        print(f"   加载训练好的权重: {weight_path}")
        model_cbam = YOLO(weight_path)
    else:
        print("   警告：未找到权重，使用随机初始化结构评估")
        model_cbam = YOLO(yaml_path)

    params_c = count_parameters(model_cbam)
    flops_c = count_flops(model_cbam.model)
    metrics_c = evaluate_model(model_cbam, data=data, device=device)
    fps_c = measure_inference_speed(model_cbam.model, device=device)
    
    print(f"   参数量: {params_c:.2f} M | GFLOPs: {flops_c:.2f} | FPS: {fps_c:.2f}")

    # --- 3. 整合数据 ---
    def get_val(m, key): return m[key] if m else 0.0

    # 基础行
    row_b = ["YOLOv8n", params_b, flops_b, get_val(metrics_b, 'mAP50'), get_val(metrics_b, 'mAP50-95'), fps_b]
    row_c = ["YOLOv8n-CBAM", params_c, flops_c, get_val(metrics_c, 'mAP50'), get_val(metrics_c, 'mAP50-95'), fps_c]
    
    # 改进百分比计算 (增加防除零保护)
    def calc_imp(v_c, v_b, is_percent=True):
        if v_b == 0: return "N/A"
        res = ((v_c - v_b) / v_b) * 100
        return f"{res:+.2f}%" if is_percent else f"{v_c - v_b:+.2f}"

    row_imp = [
        "Improvement (%)",
        calc_imp(params_c, params_b, False), # 参数量直接显示差值
        calc_imp(flops_c, flops_b, False),  # FLOPs 显示差值
        calc_imp(get_val(metrics_c, 'mAP50'), get_val(metrics_b, 'mAP50')),
        calc_imp(get_val(metrics_c, 'mAP50-95'), get_val(metrics_b, 'mAP50-95')),
        calc_imp(fps_c, fps_b)
    ]

    # --- 4. 展示与保存 ---
    headers = ["Model", "Params (M)", "GFLOPs", "mAP50", "mAP50-95", "FPS"]
    df = pd.DataFrame([row_b, row_c, row_imp], columns=headers)
    print("\n" + tabulate(df, headers='keys', tablefmt='grid', showindex=False))
    
    if save_results:
        df.to_csv(results_file, index=False, encoding='utf-8-sig')
        print(f"\n结果已保存到: {results_file}")

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    compare_models(device=device)
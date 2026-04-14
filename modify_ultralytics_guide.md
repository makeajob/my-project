# Ultralytics 框架集成 CBAM 模块详细指南

## 方法一：修改 block.py（推荐）

### 步骤 1：定位文件
找到 Ultralytics 安装目录中的 `ultralytics/nn/modules/block.py` 文件。

### 步骤 2：导入 CBAM 模块
在 `block.py` 文件的开头导入部分添加：

```python
from cbam_module import CBAM_Module
```

或者如果 `cbam_module.py` 不在 Python 路径中，使用绝对路径：

```python
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../'))
from cbam_module import CBAM_Module
```

### 步骤 3：在模块字典中注册 CBAM
找到 `block.py` 中的模的块注册字典（通常是 `__all__` 列表或类似字典），添加 CBAM：

```python
# 在 ultralytics/nn/modules/block.py 的模块定义区域添加
CBAM = CBAM_Module  # 或者直接使用 from cbam_module import CBAM
```

或者，如果你找到类似这样的代码结构：

```python
# 查找类似这样的代码
if __name__ != 'core':
    # ... 其他模块注册 ...
    # 在这里添加
    CBAM = CBAM_Module
```

### 步骤 4：修改 tasks.py 中的解析逻辑（如果需要）
找到 `ultralytics/nn/tasks.py` 文件，搜索 `_parse_model` 方法。确保它能够识别 'CBAM' 关键字。

通常不需要修改，因为 Ultralytics 框架会自动识别字典中注册的模块。

## 方法二：在 YAML 配置文件中直接使用（更简单）

### 步骤 1：确保 CBAM 模块在 Python 路径中
将 `cbam_module.py` 放在你的项目目录中，或者将其添加到 Python 路径。

### 步骤 2：修改 YAML 配置
在 YAML 配置文件中，使用完整的模块路径：

```yaml
# 在配置文件中
- [-1, 1, CBAM_Module, [256, 256, 16, 7]]  # 参数：[输入通道, 输出通道, reduction, kernel_size]
```

### 步骤 3：修改 tasks.py 以支持动态导入
在 `ultralytics/nn/tasks.py` 的 `_parse_model` 方法中，添加对自定义模块的支持：

找到类似这样的代码：
```python
def _parse_model(d, ch, verbose=True):
    # ...
    # 添加自定义模块解析
    if isinstance(m, str) and 'CBAM' in m:
        # 动态导入 CBAM 模块
        from cbam_module import CBAM_Module
        m = CBAM_Module
```

## 方法三：使用补丁文件（最简单，推荐用于实验）

创建 `patch_ultralytics.py` 文件（已提供），在训练脚本开头运行：

```python
from patch_ultralytics import patch_ultralytics
patch_ultralytics()
```

这样无需修改 Ultralytics 源码，适合快速实验。

## 验证集成是否成功

运行以下测试代码：

```python
from ultralytics import YOLO

# 加载配置文件
model = YOLO('yolov8n-cbam.yaml')

# 打印模型结构，查看是否包含 CBAM 层
print(model.model)
```.

如果看到 CBAM 相关的层，说明集成成功！


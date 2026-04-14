"""
Ultralytics 框架自定义模块注册文件

此文件用于将 CBAM 模块注册到 Ultralytics 框架中，
使其能够通过 YAML 配置文件直接使用。

使用方法：
1. 在 Ultralytics 的 ultralytics/nn/modules/__init__.py 中添加：
   from ultralytics_custom_modules import CBAM_Module
   
2. 或者在 ultralytics/nn/modules/block.py 中直接添加此模块
"""

from ultralytics.nn.modules import Conv
from cbam_module import CBAM_Module as _CBAM_Module


class CBAM(Conv):
    """
    包装 CBAM 模块以兼容 Ultralytics 框架
    
    继承自 Conv 类以保持接口一致性
    """
    
    def __init__(self, c1, c2=None, reduction=16, kernel_size=7, **kwargs):
        """
        参数:
            c1: 输入通道数
            c2: 输出通道数（CBAM 不改变通道数，这里保留接口兼容性）
            reduction: 通道压缩比例
            kernel_size: 空间注意力的卷积核大小
            **kwargs: 其他参数（保留以兼容父类接口）
        """
        # CBAM 不改变通道数，所以 c2 = c1
        c2 = c2 if c2 is not None else c1
        super().__init__(c1, c2, k=1, **kwargs)
        
        # 替换卷积层为 CBAM 模块
        self.cbam = _CBAM_Module(c1, c2, reduction, kernel_size)
    
    def forward(self, x):
        """前向传播"""
        return self.cbam(x)


# 导出模块，供 Ultralytics 框架使用
__all__ = ['CBAM', 'CBAM_Module']

# 为了兼容性，也提供一个 CBAM_Module 别名
CBAM_Module = CBAM


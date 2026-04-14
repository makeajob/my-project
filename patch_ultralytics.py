
from ultralytics.nn.modules import block
from ultralytics.nn import tasks
from cbam_module import CBAM_Module

def patch_ultralytics():
    """
    最安全的注入方式：直接在命名空间中挂载模块，
    不修改任何框架原有的函数逻辑。
    """
    try:
        # 将模块注册到 block 模块和 tasks 模块的全局命名空间
        setattr(block, 'CBAM', CBAM_Module)
        setattr(tasks, 'CBAM', CBAM_Module)
        print("✓ CBAM 模块注册成功")
        return True
    except Exception as e:
        print(f"✗ 注册失败: {e}")
        return False

if __name__ == '__main__':
    patch_ultralytics()
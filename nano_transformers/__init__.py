"""纯 PyTorch 的参考模型。导入本包不会加载编译扩展 ``cudalab._C``。"""

from .gpt import GPT, GPTConfig

__all__ = ["GPT", "GPTConfig"]

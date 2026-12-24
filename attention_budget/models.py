"""Models and the machine each one fits on. dtype is fixed per model so that runs are comparable."""
MODELS = {
    # key: (Hugging Face id, dtype, family, billions of parameters, trained for code?)
    "qwen-coder-0.5b": ("Qwen/Qwen2.5-Coder-0.5B-Instruct", "float32", "qwen2.5", 0.5, True),
    "qwen-coder-1.5b": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "float32", "qwen2.5", 1.5, True),
    "qwen-coder-3b": ("Qwen/Qwen2.5-Coder-3B-Instruct", "bfloat16", "qwen2.5", 3.1, True),
    "qwen-coder-7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", "bfloat16", "qwen2.5", 7.6, True),
    "qwen-coder-14b": ("Qwen/Qwen2.5-Coder-14B-Instruct", "bfloat16", "qwen2.5", 14.8, True),
    # the general-purpose twins: same architecture and sizes, not specialised on code
    "qwen-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "float32", "qwen2.5", 0.5, False),
    "qwen-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "float32", "qwen2.5", 1.5, False),
    "qwen-3b": ("Qwen/Qwen2.5-3B-Instruct", "bfloat16", "qwen2.5", 3.1, False),
    "qwen-7b": ("Qwen/Qwen2.5-7B-Instruct", "bfloat16", "qwen2.5", 7.6, False),
    "qwen-14b": ("Qwen/Qwen2.5-14B-Instruct", "bfloat16", "qwen2.5", 14.8, False),
    # a second family
    "deepseek-coder-1.3b": ("deepseek-ai/deepseek-coder-1.3b-instruct", "float32", "deepseek-coder", 1.3, True),
    "deepseek-coder-6.7b": ("deepseek-ai/deepseek-coder-6.7b-instruct", "bfloat16", "deepseek-coder", 6.7, True),
}

SETS = {  # which models a machine runs, and how many rows it puts in one forward pass
    "5070ti": (["qwen-coder-1.5b", "qwen-coder-0.5b", "qwen-coder-3b", "deepseek-coder-1.3b",
                "qwen-1.5b", "qwen-0.5b", "qwen-3b"], 8),                      # 16 GB
    "l4": (["qwen-coder-7b", "deepseek-coder-6.7b", "qwen-7b"], 2),            # 24 GB
    "a100": (["qwen-coder-14b", "qwen-14b"], 2),                               # 40 GB
}

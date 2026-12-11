"""Manuscript display names, separate from recorded configuration identifiers.

Reasoning and sampling settings belong in experimental descriptions. Keep raw
configuration keys and historical analysis labels unchanged.
"""

MODEL_NAMES = {
    "GPT-6": "GPT-6-Sol",
    "GPT-6 Luna": "GPT-6 Luna",
    "Haiku 5.5": "Claude Haiku 5.5",
    "gpt-oss": "gpt-oss-120b",
    "DeepSeek": "DeepSeek-V4.1-Flash-1017",
    "GLM": "GLM-5.3",
    "Nemotron": "NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4",
    "Inkling": "Inkling-2-Small",
    "Muse": "Muse-Spark-Open-816B-A42B-NVFP4",
    "Llama 3.3": "Llama-3.3-70B-Instruct",
}

SWEEP_NAMES = dict(zip([
    "gpt-6-sol", "gpt-6-luna", "claude-haiku-5-5", "gpt-oss-120b",
    "deepseek-v4.1-flash-think", "glm-5.3", "nemotron-3-ultra-think",
    "inkling-2-small", "muse-spark-open", "llama-3.3-70b",
], MODEL_NAMES))

PANEL_NAMES = {
    "gpt6": "GPT-6", "gptoss": "gpt-oss", "deepseek_off": "DeepSeek",
    "glm": "GLM", "nemotron_off": "Nemotron", "inkling_off": "Inkling",
    "muse_none": "Muse",
}

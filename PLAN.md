# MVBench 下一步执行计划

## Summary
目标先做 `Qwen3-VL-32B-Thinking` 在标准 MVBench 上的可复现基线，不先混入长视频检索系统。当前本地已具备三个关键条件：`VLMEvalKit` 已内置 MVBench 数据集入口，本地已有模型目录 `/root/.cache/modelscope/hub/models/Qwen/Qwen3-VL-32B-Thinking`，并且项目已有 `doc/mvbench.md` 可继续记录方案。

## Key Changes
- 新增一个独立评测配置，建议放在 `VLMEvalKit/configs/qwen3_vl_32b_thinking_mvbench.json`，不直接改 `VLMEvalKit/vlmeval/config.py`。
- 配置里固定使用本地模型路径，避免重新下载远端模型。
- 第一轮数据集只跑 `MVBench_8frame`，作为 smoke test 和低成本基线。
- 第二轮再跑 `MVBench_64frame`，作为主结果。
- 暂不优先跑 `MVBench_MP4_1fps`，除非 `MVBench_64frame` 结果稳定后还需要 video-native / fps 方案对比。
- 模型生成参数固定为 `temperature=0`、`max_new_tokens=8`、`top_p=1.0`，避免 Thinking 模型输出长解释影响多选题评分。
- 优先使用 `use_vllm=true` 跑完整评测；如果 vLLM 出错，再切到 `use_vllm=false` 做 Transformers 兼容性排查。

## Execution
- 使用统一环境和路径：
```bash
cd /share/project/chengweiwu/code/chatSearch/bohao/longvideounderstand/VLMEvalKit
conda activate qwen
```

- 先准备配置文件，模型项使用：
```json
{
  "class": "Qwen3VLChat",
  "model_path": "/root/.cache/modelscope/hub/models/Qwen/Qwen3-VL-32B-Thinking",
  "use_custom_prompt": false,
  "use_vllm": true,
  "temperature": 0,
  "max_new_tokens": 8,
  "top_p": 1.0,
  "top_k": 1,
  "repetition_penalty": 1.0,
  "presence_penalty": 0.0
}
```

- 数据项第一版使用：
```json
{
  "MVBench_8frame": {},
  "MVBench_64frame": {}
}
```

- 先只跑 8 帧版本：
```bash
python run.py \
  --config configs/qwen3_vl_32b_thinking_mvbench.json \
  --work-dir ./outputs/qwen3_vl_mvbench \
  --mode all \
  --reuse
```

- 如果需要拆阶段，先推理后评分：
```bash
python run.py --config configs/qwen3_vl_32b_thinking_mvbench.json --work-dir ./outputs/qwen3_vl_mvbench --mode infer --reuse
python run.py --config configs/qwen3_vl_32b_thinking_mvbench.json --work-dir ./outputs/qwen3_vl_mvbench --mode eval --reuse
```

## Test Plan
- 第一项验收：`MVBench_8frame` 能完整生成预测文件，没有大面积 `Failed to obtain answer via API.`。
- 第二项验收：评分文件能生成，能看到 overall accuracy 和 20 类任务的 per-task accuracy。
- 第三项验收：检查 invalid output rate，若模型输出不是 A/B/C/D 或包含大量解释，则继续压低 `max_new_tokens` 或调整后处理。
- 第四项验收：`MVBench_8frame` 稳定后再跑 `MVBench_64frame`，比较 8 帧和 64 帧是否提升时序类任务。
- 第五项验收：把命令、配置、输出路径、关键结果写入项目记录，不记录与长视频无关或失败的无效尝试。

## Assumptions
- 默认使用 `qwen` conda 环境。
- 默认仓库根目录是 `/share/project/chengweiwu/code/chatSearch/bohao/longvideounderstand`。
- 默认模型路径是 `/root/.cache/modelscope/hub/models/Qwen/Qwen3-VL-32B-Thinking`。
- 默认先做标准 MVBench direct baseline，不把长视频检索系统接进去。
- 默认输出目录使用 `VLMEvalKit/outputs/qwen3_vl_mvbench`。
- 后续如果要证明你的长视频系统价值，再单独做 `Long-MVBench` 扩展实验。

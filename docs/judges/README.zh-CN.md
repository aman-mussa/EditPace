# 评委

[English](README.md) · [全部文档](../README.zh-CN.md)

## 内置评委

| 评委 | 模型 | 给出什么 |
|---|---|---|
| EditScore | Qwen3-VL-8B-Instruct 加 EditScore LoRA | 总分、指令遵循、一致性、感知质量；结论看总分 |
| PVC-Judge | Qwen3-VL-8B-Instruct 加 PVC-Judge LoRA | 两张图里哪张编辑得更好，两种顺序各判一次 |

## 加一个评委：评委卡

一个新的视觉语言评委就是一个 TOML 文件，叫**评委卡**，不用写 Python，就像在 lm-evaluation-harness 里加一个任务。把它放进 `judges/`、放进 `EDITPACE_JUDGE_CARDS` 指定的文件夹，或者放进你自己的包、登记在入口点组 `editpace.judge_cards` 下。

```toml
name = "my_judge"
version = "my-judge-v1"                # 提示词或解析方式改了，就改这个版本号
model = "My-Judge-7B"                  # 放在 EDITPACE_JUDGE_MODELS 下，或写绝对路径
images = ["source", "edited"]          # 提示词后面依次放哪几张图

[prompt]
text = "Rate this edit: {instruction}. Answer 'Quality: N' and 'Faithfulness: N' (1-5)."

[scores]
names = ["Quality", "Faithfulness"]    # 在回复里找这些名字
range = [1, 5]                         # 超出这个范围的数字算读不出
combine = "mean"                       # 多个分合成一个：mean、min、max、sum 或 first
```

一张卡可以给每种编辑类型各写一个提示词模板；`judges/imgedit_judge.toml` 是一个完整的例子。

## 试一试

```bash
# 这张卡能不能读懂这段回复？（CPU，一秒钟）
editpace judge test my_judge --reply "Quality: 4  Faithfulness: 3"
# 在 GPU 上真正判一次：印出提示词、回复和读出的分数
editpace judge test my_judge --image in.png --edited out.png --instruction "add a dog"
# 用在运行上
editpace evaluate --method teacache --split screen --evaluator my_judge
```

评委卡的评分器会写出评委的平均分、它和 D0 的配对差及按照片的区间，以及读不出的回复所占的比例。

## 验证

新评委一开始**只作参考**：数字会显示，但不改变任何结论。要让它能发出警告，就验证它：

```bash
editpace judge validate my_judge --limit 300   # 快速看一眼
editpace judge validate my_judge               # 全部 3,506 对
editpace judge list                            # 每张卡和它的结果
```

`validate` 在 VCReward-Bench 的 3,506 对专家标注上跑评委，每块 GPU 跑一份。评委给一对里的两个编辑各打一个分，分高的就是它选的；分数相同或回复读不出，算没选，按错算。准确率只在专家选了一边的那些对上计算。满足下面两条就算**通过**：

- 准确率 95 % 区间的下端高于 **0.561**，也就是永远选第一张图能得到的分数；
- 至少在**一半**的对上选了一边（覆盖率 ≥ 0.5）。

例子：ImgEdit-Judge 没有通过（准确率 0.330，覆盖率 0.47）。它的模型对其中两个模板用了另一种格式作答，`judge test --reply` 一下就能看出来。

`--from-raw` 只重新汇总已经做过的评判；`--export-dir` 指定基准文件的位置。

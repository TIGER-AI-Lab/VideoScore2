# VideoScore2
This is the official repo for our paper: "VideoScore2: Think before You Score in Generative Video Evaluation"

Published in **Transactions on Machine Learning Research (TMLR, 07/2026)** ([OpenReview](https://openreview.net/forum?id=MpkVh4jH44) · [arXiv:2509.22799](https://arxiv.org/abs/2509.22799)).

<a target="_blank" href="https://arxiv.org/abs/2509.22799">
<img style="height:22pt" src="https://img.shields.io/badge/-Paper-red?style=flat&logo=arxiv"></a>
<a target="_blank" href="https://openreview.net/forum?id=MpkVh4jH44">
<img style="height:22pt" src="https://img.shields.io/badge/-TMLR%202026-blue?style=flat"></a>
<a target="_blank" href="https://github.com/TIGER-AI-Lab/VideoScore2">
<img style="height:22pt" src="https://img.shields.io/badge/-Code-green?style=flat&logo=github"></a>
<a target="_blank" href="https://tiger-ai-lab.github.io/VideoScore2/">
<img style="height:22pt" src="https://img.shields.io/badge/-🌐%20Website-blue?style=flat"></a>
<a target="_blank" href="https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2">
<img style="height:22pt" src="https://img.shields.io/badge/-🛢️%20Dataset-red?style=flat"></a>
<a target="_blank" href="https://huggingface.co/TIGER-Lab/VideoScore2">
<img style="height:22pt" src="https://img.shields.io/badge/-🤗%20Models-red?style=flat"></a>
<a target="_blank" href="https://huggingface.co/spaces/TIGER-Lab/VideoScore2">
<img style="height:22pt" src="https://img.shields.io/badge/-🤗%20Space-blue?style=flat"></a>
<a target="_blank" href="https://huggingface.co/datasets/hexuan21/VideoScore2_video_cache">
<img style="height:22pt" src="https://img.shields.io/badge/-🤗%20Video_50k_cache-red?style=flat"></a>
<a target="_blank" href="https://x.com/DongfuJiang/status/1973465380028031463">
<img style="height:22pt" src="https://img.shields.io/badge/-Post-black?style=flat&logo=x&logoColor=white"></a>
<br>

## VideoScore (v1 and v1.1)
"VideoScore: Building Automatic Metrics to Simulate Fine-grained Human Feedback for Video Generation" (EMNLP 2024)

[Paper](https://arxiv.org/abs/2406.15252)

[Github Repo](https://github.com/TIGER-AI-Lab/VideoScore)

## News/TODO
- [x] Support 11 baselines: `AIGVE-MACS`, `DeQA-Score`, `Dover`, `ImageReward`, `Q-Align`, `Q-Insight`, `UnifiedReward`, `VideoPhy2-auto-eval`, `VideoReward`, `VisionReward`, `VideoScore1`. Some are not reported in the paper due to length contraint.
- [x] Support 5 benchmarks: in-domain: VideoScore-Bench-v2, out-of-domain: VideoGenReward-Bench,  T2VQA-DB (converted to preference version), MJ-Bench-Video, VideoPhy2-test.

## Introduction
Recent advances in text-to-video generation have produced increasingly realistic and diverse content, yet evaluating such videos remains a fundamental challenge due to their multi-faceted nature encompassing visual quality, semantic alignment, and physical consistency. Existing evaluators and reward models are limited to single opaque scores, lack interpretability, or provide only coarse analysis, making them insufficient for capturing the comprehensive nature of video quality assessment. We present VideoScore2, a multi-dimensional, interpretable, and human-aligned framework that explicitly evaluates visual quality, text-to-video alignment, and physical/common-sense consistency while producing detailed chain-of-thought rationales. Our model is trained on a large-scale dataset VideoFeedback2 containing 27,168 human-annotated videos with both scores and reasoning traces across three dimensions, using a two-stage pipeline of supervised fine-tuning followed by reinforcement learning with Group Relative Policy Optimization (GRPO) to enhance analytical robustness. Extensive experiments demonstrate that VideoScore2 achieves superior performance with 44.35 (+5.94) accuracy on our in-domain benchmark VideoScore-Bench-v2 and 50.37 (+4.32) average performance across four out-of-domain benchmarks (VideoGenReward-Bench, VideoPhy2, etc), while providing interpretable assessments that bridge the gap between evaluation and controllable generation through effective reward modeling for Best-of-N sampling.


## Inference
For running inference of VideoScore2, firstly install: 
```
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
pip install transformers==4.53.2
pip install qwen-vl-utils
pip install accelerate
pip install opencv-python-headless
pip install scipy
pip install numpy==2.2.6
```

Run inference on one video:
```
python vs2_inference.py \ 
  --video_path=<path of your video> \
  --t2v_prompt=<corresponding text prompt for your video>
```

## Training
VideoScore2 is trained in two stages, SFT and RL, where the SFT checkpoint is used to initialize the RL stage.

For details, please check [training/README.md](training/README.md)

## Evaluation
We test VideoScore2 and many other baselines on our test set [VideoScore-Bench-v2](https://huggingface.co/datasets/TIGER-Lab/VideoFeedback2/tree/main) and other Out-Of-Domain (OOD) benchmarks: 
- VideoGen-Reward-Bench (pairwise preference benchmark), 
- T2VQA-DB (we convert it to a pairwise preference benchmark)
- MJ-Bench-Video (point score)
- Video-Phy2-test (point score)

For details, please check [eval/README.md](eval/README.md)

### Using VideoScore2 in FastVideo Eval

[FastVideo Eval](https://github.com/fastvideo-project/fastvideo-eval/blob/834b230358e098581766ccca13fc28c5392d1093/README.md#install) registers the `videoscore2` metric with the public VideoScore2 checkpoint. Its default extra includes the metric. On a CUDA machine, pass the generated video and its original prompt:

```python
from fastvideo_eval import create_evaluator

evaluator = create_evaluator(metrics=["videoscore2"], device="cuda")
results = evaluator.evaluate(
    samples=[{
        "video": "/path/to/generated.mp4",
        "text_prompt": "The original prompt used to generate this video",
    }]
)
score = results[0]["videoscore2"]
print(score.score)
print({key: score.details[key] for key in (
    "visual_quality", "text_alignment", "physical_consistency"
)})
```

The [adapter](https://github.com/fastvideo-project/fastvideo-eval/blob/834b230358e098581766ccca13fc28c5392d1093/fastvideo_eval/metrics/videoscore2/metric.py) defaults to greedy decoding with a 2 FPS target sampling rate. Record the evaluator commit, sampling rate, and decoding settings when reporting scores. The [reference fixture](https://github.com/fastvideo-project/fastvideo-eval/blob/834b230358e098581766ccca13fc28c5392d1093/tests/reference_scores/videoscore2.json) records the component scores and decoding settings for one example.

## Acknowledgement
This project builds upon several open-source frameworks:
- Thanks [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for the SFT framework and codebase!
- Thanks [Video-R1](https://github.com/tulerfeng/Video-R1) for the Video RL framework and codebase!

## Citation
Machine-readable citation metadata for the [TMLR 2026](https://openreview.net/forum?id=MpkVh4jH44) publication is available in [CITATION.cff](CITATION.cff). The journal BibTeX is provided below.

```bibtex
@article{
he2026videoscore,
title={VideoScore2: Think Before You Score In Generated Video Evaluation},
author={Xuan He and Dongfu Jiang and Ping Nie and Minghao Liu and Zhengxuan Jiang and Mingyi Su and Wentao Ma and Junru Lin and Chun Ye and Yi Lu and Keming Wu and Benjamin Schneider and Quy Duc Do and Zhuofeng Li and Yiming Jia and Yuxuan Zhang and Guo Cheng and Haozhe Wang and Wangchunshu Zhou and Qunshu Lin and Yuanxing Zhang and Ge Zhang and Wenhao Huang and Wenhu Chen},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2026},
url={https://openreview.net/forum?id=MpkVh4jH44},
note={}
}
```

For the [arXiv preprint](https://arxiv.org/abs/2509.22799), use:

```bibtex
@misc{he2025videoscore2thinkscoregenerative,
      title={VideoScore2: Think before You Score in Generative Video Evaluation}, 
      author={Xuan He and Dongfu Jiang and Ping Nie and Minghao Liu and Zhengxuan Jiang and Mingyi Su and Wentao Ma and Junru Lin and Chun Ye and Yi Lu and Keming Wu and Benjamin Schneider and Quy Duc Do and Zhuofeng Li and Yiming Jia and Yuxuan Zhang and Guo Cheng and Haozhe Wang and Wangchunshu Zhou and Qunshu Lin and Yuanxing Zhang and Ge Zhang and Wenhao Huang and Wenhu Chen},
      year={2025},
      eprint={2509.22799},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.22799}, 
}

```

# ASR 选型：FunASR（SeACo-Paraformer + CAM++），弃 Whisper

中文问诊对话转写选 FunASR 全家桶：SeACo-Paraformer-large（热词版，可注入科室药名/检查词表提升术语召回）+ FSMN-VAD + 标点恢复 + CAM++ 说话人分离。弃 Whisper 系：中文 CER 高约 5 个百分点、有幻觉（病历场景不可接受）、纯 CPU 慢 1-2 个数量级、pyannote 分离还需 HF 门控授权。FunASR 在诊所 GPU 与开发机 CPU 双档都能跑，MIT/Apache 许可可商用。依据见 docs/research/local-asr-llm-options.md。

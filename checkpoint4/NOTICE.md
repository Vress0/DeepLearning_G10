# Checkpoint 4 source notice

Copyright 2026 Vress0. The original code in the [Checkpoint 4 source list](SOURCE_FILES.txt) is provided under the [Apache License, Version 2.0](LICENSE). This notice is limited to the listed files. Earlier repository contributions, third-party software, datasets, models and weights retain their separate terms. No rights to competition data or third-party models are granted here.

The public research notebooks are modified copies. G10 removed outputs, replaced embedded Kimi calibration and Flash projection and syntax parameters with external inputs, and omitted private data and runtime artifacts. The public verification scripts work on aggregate tables, with a separate optional row-level path. The original experiment records and scores refer to the private runs.

## Sources and acknowledgments

- [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) and [competition rules](https://www.kaggle.com/competitions/name-that-llm/rules). No competition text or row-level predictions are included in this release.
- Qwen Team, [Qwen 3](https://www.kaggle.com/models/qwen-lm/qwen-3) and [Qwen 3 Embedding](https://www.kaggle.com/models/qwen-lm/qwen-3-embedding). See the original notebooks for attribution to adapter and model providers, including Dhruv Tibarewal, suntree0801 and nischaydnk.
- [Siddhant Rajhans, Name That LLM pipeline code](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code), Apache 2.0. The streaming and scoring routines use the original reader interfaces and storage conventions. G10 adapted the loading, batching, alignment and fallback paths. See the notices in the individual notebooks for Z.AI GLM, Ramesh Arvind, Moonshot AI Kimi K3, andy2709, LumiBee, Areeb Ali, Ertuğrul Özer and StupidXie.
- The Flash comparison used matched and filtered pairs from c0nn1e, alperen5252525 and davidpiln. G10 changed the topic filtering and trained the projections. Neither the upstream datasets nor the resulting learned coefficients are distributed here. Source links and attribution are preserved in the V13 notebooks.
- The Context Guard experiment credits Omer Faruk Merey and Yang Kuang Ou. The public links in the notebooks identify the source materials. The comparison did not use the authors' hidden-test predictions.

The model-input lists document references only. Readers must obtain any required resources from the source under applicable terms. Do not use the recorded scores as evidence of a rerun of these public copies.

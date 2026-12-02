# Source provenance

Copyright (c) 2026 The TacWAM Authors. TacWAM additions are released under the MIT license in LICENSE. FastWAM's copyright notice is retained there, and its complete upstream license is reproduced in LICENSES/FastWAM-MIT.txt.

This package builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM), whose license is [MIT](https://github.com/yuantianyuan01/FastWAM/blob/main/LICENSE). The Wan backbone, VAE, text and loading implementations include adaptations from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) and [Wan2.2](https://github.com/Wan-Video/Wan2.2), which distribute their code under Apache-2.0. These portions retain their terms; a complete copy is included in LICENSES/Apache-2.0.txt. Modified source files identify the adaptations. The distribution's SPDX expression includes both MIT and Apache-2.0; this does not replace either upstream license.

Pretrained components are external dependencies. The [Wan2.2-TI2V-5B model card](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and [UMT5 model card](https://huggingface.co/google/umt5-xxl) identify Apache-2.0 licenses; conversions are loaded from the DiffSynth model repositories. Consult the respective model cards and license files when acquiring or redistributing weights.

The shared trainer and configuration layer support two-stage training, chunked inference and the three paper ablations. A user Dataset or DataLoader supplies tensor dictionaries to the trainer.

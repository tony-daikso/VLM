#!/bin/bash
set -x
R=~/Desktop/Tony/holoct_thin
export PIP_CACHE_DIR=$R/cache/pip HF_HOME=$R/cache/hf TMPDIR=$R/tmp
python3 -m venv $R/env
P=$R/env/bin/pip
$P install -q --upgrade pip
$P install -q torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
$P install -q transformers==4.57.0 tokenizers==0.22.0 monai==1.5.0 timm==1.0.19 einops==0.6.1 accelerate==1.10.0 numpy==1.26.4 scipy==1.14.0 nibabel==5.2.1 huggingface-hub==0.34.4 safetensors==0.6.2 pillow==10.4.0 tqdm==4.67.1 packaging==25.0 Jinja2==3.1.6
$R/env/bin/python -c "import torch,transformers,monai;print(\"OK\",torch.__version__,torch.version.cuda,transformers.__version__,monai.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))"
$R/env/bin/python -c "from huggingface_hub import snapshot_download as s; print(s(\"Alibaba-DAMO-Academy/HoloCT-8B\", local_dir=\"$R/weights/HoloCT-8B\"))"
du -sh $R/weights/HoloCT-8B
echo SETUP_DONE

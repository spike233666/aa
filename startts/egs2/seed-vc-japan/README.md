## 下载
配置aws configure --profile vanka0051

bash download.sh

## 训练
训练脚本 train_gpt_new_v1_japan.sh

bash train_gpt_new_v1_japan.sh

脚本中参数：

    --pretrained-ckpt 训练好的seedvc ckpt路径 \
    --gpt-ckpt 提取gpt latent用的gpt ckpt路径 \
    --run-name 实验名 \


训练前需要更改train_gpt_new_v1_japan.py的dataset初始化使用的filelist。

## 推理
python inference_end2end_japan.py

目前是根据filelist推理，可以适当更改

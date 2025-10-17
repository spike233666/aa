```
aws configure --profile vanka0051 
access_key：SswZFN6rQkxj2Wo8
secret_key：81WrmjoVZcqNg8rnYzglnL5JKc2Wb2YB
```

### cd 项目
```
cd startts/startts/egs2/japan_step1
1、下载模型文件与filelist
# aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/xiandanhuang/202502 202502 --recursive
# aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/xiandanhuang/filelist_japan filelists --recursive
bash ft_scode.sh 0 0
```

### 微调 gpt
```
根据gpu情况更改ft_scode.sh中num_processes
# accelerate launch --num_processes 2 --main_process_port=9998 train_scode_gpt.py -c config_scode_gpt.yaml -m exp_v1/
bash ft_scode.sh 4 4
```

### infer gpt
```
bash ft_scode.sh 5 5
```

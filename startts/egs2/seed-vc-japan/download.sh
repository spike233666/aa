#aws configure --profile vanka0051
aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/supersonic/seedvc_japan/202502 202502/ --recursive
aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/supersonic/seedvc_japan/MaskGCT_model MaskGCT_model/ --recursive
aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/supersonic/seedvc_japan/checkpoints checkpoints/ --recursive
aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/supersonic/seedvc_japan/checkpoints_backup checkpoints_backup/ --recursive
aws --profile vanka0051 --endpoint-url=http://shylf-inner-boss.bilibili.co s3 cp s3://vanka0051/supersonic/seedvc_japan/filelists filelists/ --recursive


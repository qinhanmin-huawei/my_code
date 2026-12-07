rm -rf /tmp/torchinductor_root/*
rm -rf ~/.triton/dump
rm -rf ~/.triton/cache



# 自定义路径为 /your/custom/path
export TORCH_COMPILE_DEBUG_DIR="/data/q00887602/test_from_community/Community-Use-Case-Testing"
export TORCH_COMPILE_DEBUG=1
# export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

# 然后运行你的脚本
pytest -v  /data/q00887602/test_from_community/Community-Use-Case-Testing/v2.13.0/inductor_npu/test_torchinductor_opinfo.py -k comprehensive_nn_functional_multilabel_soft_margin_loss_npu_float32 2>&1 | tee res.log
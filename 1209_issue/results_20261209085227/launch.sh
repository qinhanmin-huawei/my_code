rm -rf /tmp/torchinductor_root/*
rm -rf ~/.triton/dump
rm -rf ~/.triton/cache



# 自定义路径为 /your/custom/path
export TORCH_COMPILE_DEBUG_DIR="/data/q00887602/TritonAutomation/result_log"
export TORCH_COMPILE_DEBUG=1
# export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1

# 然后运行你的脚本

export PYTHONPATH="/data/q00887602/TritonAutomation/testcase/inductorfeaturecases/01_Aten_OP"
inductor_generalize=normal pytest -v testcase/inductorfeaturecases/01_Aten_OP/script/decomposition/test_aten_addmv.py 2>&1 | tee res.log


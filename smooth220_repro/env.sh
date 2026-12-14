# Source this file, or run commands with `micromamba run -p` and the prefix below.
export MAMBA_ROOT_PREFIX=/home/sun/.local/share/micromamba
export SMOOTH220_ENV=/home/sun/.local/share/smooth220-repro
export PATH="/home/sun/.local/bin:${SMOOTH220_ENV}/bin:${PATH}"
export LD_LIBRARY_PATH="${SMOOTH220_ENV}/lib:${SMOOTH220_ENV}/targets/x86_64-linux/lib:${SMOOTH220_ENV}/lib/python3.12/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

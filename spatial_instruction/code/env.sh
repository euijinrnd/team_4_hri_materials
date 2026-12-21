# Source this before any openpi / LIBERO command. Keeps all caches inside the project dir.
export HRI_ROOT=/home/euijinrnd/workspace/hri-course
export OPENPI_ROOT=$HRI_ROOT/openpi
export UV_CACHE_DIR=$HRI_ROOT/.cache/uv
export UV_PYTHON_INSTALL_DIR=$HRI_ROOT/.cache/uv-python
export UV_LINK_MODE=hardlink   # copy mode left truncated files on this Lustre FS
export OPENPI_DATA_HOME=$HRI_ROOT/.cache/openpi
export LIBERO_CONFIG_PATH=$HRI_ROOT/.cache/libero_config
export HF_HOME=$HRI_ROOT/.cache/huggingface
export XDG_CACHE_HOME=$HRI_ROOT/.cache/xdg
export MPLCONFIGDIR=$HRI_ROOT/.cache/matplotlib
export WANDB_MODE=disabled

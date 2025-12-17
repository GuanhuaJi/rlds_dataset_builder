export SRC_DATASET=utaustin_mutex      # key in RLDS_DATASET_CONFIGS
export SRC_VERSION=0.1.0               # source RLDS version
export TRG_ROOT=/home/abinayadinesh/rovi_aug_extension_full
export START_EP=0                      # optional (inclusive)
export END_EP=200                      # optional (exclusive)
export RLDS_STORAGE=gs://gresearch/robotics   # or a local mirror path
export TFDS_DATA_DIR=/home/guanhuaji/tensorflow_datasets  # where output goes
tfds build --overwrite
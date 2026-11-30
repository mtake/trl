#!/usr/bin/env bash

# for macOS
if command -v gdate &> /dev/null
then
    DATE_CMD=gdate
else
    DATE_CMD=date
fi

START_TIME="$(${DATE_CMD} +%s)"
START_TIME_STR="$(${DATE_CMD} -d @${START_TIME} +%Y%m%d-%H%M%S)"
# @@@ahoaho XXX
#BASENAME="$(basename "${BASH_SOURCE}" .sh)"
if [[ -z "${SLURM_JOB_NAME:-}" ]]; then
    # this is not a slurm job
    SCRIPTNAME="${BASH_SOURCE}"
elif [[ -t 0 || -t 1 ]]; then
    # srun --pty connects stdio to tty
    SCRIPTNAME="${BASH_SOURCE}"
else
    # sbatch
    SCRIPTNAME="${SLURM_JOB_NAME}"
fi
BASENAME="$(basename "${SCRIPTNAME}" .sh)"
HOSTNAME_S="$(hostname -s)"
LOGFILE="${BASENAME}-${START_TIME_STR}-${HOSTNAME_S}.log"

cleanup() {
    echo "XXX SIGNAL_RECEIVED" | tee -a ${LOGFILE}
    END_TIME="$(${DATE_CMD} +%s)"
    END_TIME_STR="$(${DATE_CMD} -d @${END_TIME} +%Y%m%d-%H%M%S)"
    echo "XXX DATETIME ${END_TIME_STR}" | tee -a ${LOGFILE}
    echo "XXX ELAPSED_SECS $((END_TIME - START_TIME))" | tee -a ${LOGFILE}
    exit 1
}
trap cleanup INT TERM HUP

echo "XXX LOGFILE ${LOGFILE}" | tee -a ${LOGFILE}
echo "XXX DATETIME ${START_TIME_STR}" | tee -a ${LOGFILE}

VENV=../../.venv
if [[ -d "${VENV}" ]]; then
    source "${VENV}/bin/activate"
fi

ENV=""
ENV="TOKENIZERS_PARALLELISM=false ${ENV}"
ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${ENV}"  # deprecated
ENV="PYTORCH_ALLOC_CONF=expandable_segments:True ${ENV}"
ENV="NCCL_DEBUG=INFO ${ENV}"

if true; then
ENV="CUDA_LAUNCH_BLOCKING=1 ${ENV}"
ENV="TORCH_USE_CUDA_DSA=1 ${ENV}"
fi

if false; then
ENV="TORCH_CPP_LOG_LEVEL=INFO ${ENV}"
ENV="TORCH_DISTRIBUTED_DEBUG=DETAIL ${ENV}"

ENV="NCCL_DEBUG_SUBSYS=ALL ${ENV}"

ENV="NCCL_ASYNC_ERROR_HANDLING=1 ${ENV}"  # deprecated

ENV="TORCH_NCCL_ASYNC_ERROR_HANDLING=1 ${ENV}"

#ENV="NCCL_P2P_DISABLE=1 ${ENV}"
#ENV="NCCL_SHM_DISABLE=1 ${ENV}"
#ENV="NCCL_IB_DISABLE=1 ${ENV}"
fi

# @@@ahoaho XXX
#DATASET=trl-lib/ultrafeedback_binarized
#DATASET=datasets/retriever_call_train_data.granite4_8b.jsonl
#DATASET=datasets/retriever_call_train_data.granite4_8b.v2.0406.jsonl
#DATASET=zragrtrvr.yaml
#DATASET=zragrtrvr.v2.yaml
#DATASET=zragrtrvr.v3.0512b.yaml
#DATASET=zragrtrvr.v3.0513.yaml
DATASET=zragrtrvr.v4.0528.yaml

DATASET_S="${DATASET##*/}"
if [[ "${DATASET_S}" == *.yaml ]]; then
    DATASET_S="${DATASET_S%.yaml}"
    USE_CONFIG=1
elif [[ "${DATASET_S}" == *.jsonl ]]; then
    DATASET_S="${DATASET_S%.jsonl}"
elif [[ "${DATASET_S}" == *.json ]]; then
    DATASET_S="${DATASET_S%.json}"
fi

if [[ -n "${DATASET_S}" ]]; then
    _DATASET_S="-${DATASET_S}"
else
    _DATASET_S=""
fi

# @@@ahoaho XXX
#MODEL=Qwen/Qwen2-0.5B-Instruct
#MODEL=Qwen/Qwen3-0.6B
#MODEL=ibm-granite/granite-3.3-8b-instruct
#MODEL=ibm-granite/granite-4.0-micro
#MODEL=ibm-granite/granite-4.0-h-micro
#MODEL=ibm-granite/granite-4.0-h-tiny
####MODEL=ibm-granite/granite-4.0-h-small  # may cause OSError due to slow system system
####MODEL=models/granite-4.0-h-small
####MODEL=ibm-granite/granite-4.1-8b
####MODEL=models/granite-4.1-8b
####MODEL=models/granite-4.2-8b-prerelease-r260622a
MODEL=ibm-research/granite-5.0-20b-rl-preview
####MODEL=trainer_output/granite-4.1-8b-retriever_call_train_data.granite4_8b.v2.0406-SFT-sft-20260409-150354-p4-r26-n3-g418b-3epochs-8192length-rtrvr.v2
####MODEL=trainer_output/granite-4.1-8b-retriever_call_train_data.granite4_8b.v2.0406-SFT-sft-20260416-100514-p1-r23-n3-g418b-3epochs-8192length-rtrvr.v2-transformers4576
####MODEL=trainer_output/granite-4.1-8b-zragrtrvr.v3.0512b-SFT-sft-20260512-140204-p4-r17-n4-g418b-3epochs-8192length-rtrvr.v3-0512b
####MODEL=trainer_output/granite-4.1-8b-zragrtrvr.v3.0513-SFT-sft-20260513-110924-p5-r16-n2-g418b-3epochs-8192length-rtrvr.v3-0513
####MODEL=trainer_output/granite-4.1-8b-zragrtrvr.v4.0528-SFT-sft-20260529-055302-p2-r10-n2-g418b-3epochs-8192length-rtrvr.v4-0528
#MODEL=models/granite-4.1-30b
#MODEL=trainer_output/granite-4.1-30b-zragrtrvr.v2-SFT-sft-20260421-134025-p6-r14-n1-g4130b-3epochs-8192length-rtrvr.v2

#ACCELERATE_CONFIG=accelerate_configs/multi_gpu_2proc.yaml  # SFT CUDA OOM for g338b, DPO OK for q205b, DPO CUDA OOM for g338b, g4m, DPO CUDA OOM for g338b dtype=bfloat16, DPO OK for g4m, g4hm dtype=bfloat16
#ACCELERATE_CONFIG=accelerate_configs/multi_gpu_4proc.yaml  # SFT CUDA OOM for g338b, DPO CUDA OOM for g338b, g4m, DPO CUDA OOM for g338b, g4ht dtype=bfloat16, DPO OK for g4m, g4hm dtype=bfloat16
#ACCELERATE_CONFIG=accelerate_configs/multi_gpu_8proc.yaml  # DPO CUDA OOM for g338b, g4m, DPO CUDA OOM for g338b, g4ht dtype=bfloat16
#ACCELERATE_CONFIG=accelerate_configs/fsdp1_1node_1proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/fsdp1_1node_2proc.yaml  # DPO CUDA BUSY for q205b
#ACCELERATE_CONFIG=accelerate_configs/fsdp1_1node_4proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/fsdp1_1node_8proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/fsdp2_1node_1proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/fsdp2_1node_2proc.yaml  # SFT OK for g338b, g4m, g4hm, g4ht, DPO CUDA BUSY for q205b, DPO CUDA BUSY for q205b, g4m dtype=bfloat16
#ACCELERATE_CONFIG=accelerate_configs/fsdp2_1node_4proc.yaml  # DPO CUDA BUSY for q205b dtype=bfloat16
#ACCELERATE_CONFIG=accelerate_configs/fsdp2_1node_8proc.yaml  # SFT OK for g4hs
#ACCELERATE_CONFIG=accelerate_configs/zero1_1node_1proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero1_1node_2proc.yaml  # SFT CUDA OOM
#ACCELERATE_CONFIG=accelerate_configs/zero1_1node_4proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero1_1node_8proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero2_1node_1proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero2_1node_2proc.yaml  # SFT CUDA OOM
#ACCELERATE_CONFIG=accelerate_configs/zero2_1node_4proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero2_1node_8proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero3_1node_1proc.yaml
#ACCELERATE_CONFIG=accelerate_configs/zero3_1node_2proc.yaml  # SFT CUDA OOM for g338b, DPO OK for g4m, g4hm, g4ht dtype=bfloat16, DPO CUDA OOM for g418b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1
#ACCELERATE_CONFIG=accelerate_configs/zero3_1node_4proc.yaml  # SFT OK for g338b, DPO OK for q205b, g338b, g4m, g4hm, g4ht dtype=bfloat16, DPO CUDA OOM for g4hs dtype=bfloat16, DPO OK for g418b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1, DPO CUDA OOM for g4130b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1, DPO CUDA OOM for g5020brlpre
ACCELERATE_CONFIG=accelerate_configs/zero3_1node_8proc.yaml  # DPO OK for g338b dtype=bfloat16, DPO CUDA OOM for g4hs dtype=bfloat16, DPO CUDA OOM for g4hs dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1, DPO OK for g4hs offload_optimizer_device=cpu offload_param_device=cpu dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1, DPO OK for g4130b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1, DPO OK for g5020brlpre dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1
####ACCELERATE_CONFIG=accelerate_configs/zero3_1node_8proc_offload.yaml  # DPO OK for g4hs dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1

ACCELERATE_OPT=""
#ACCELERATE_OPT="${ACCELERATE_OPT} --num_processes 2"
#ACCELERATE_OPT="${ACCELERATE_OPT} --num_processes 4"
#ACCELERATE_OPT="${ACCELERATE_OPT} --num_processes 8"
#ACCELERATE_OPT="${ACCELERATE_OPT} --offload_optimizer_device cpu"  # for zero_stage>=2  # DPO OK for g4hs
#ACCELERATE_OPT="${ACCELERATE_OPT} --offload_param_device cpu"  # for zero_stage>=3  # DPO OK for g4hs

#OUTPUT_DIR="trainer_output/${MODEL##*/}${_DATASET_S}-dpo-${START_TIME_STR}-${HOSTNAME_S}"  # NOTE neither timestamp nor hostname works with preemptable queue
OUTPUT_DIR="trainer_output/${MODEL##*/}${_DATASET_S}-dpo"  # NOTE neither timestamp nor hostname works with preemptable queue

echo "================== ENVIRONMENT VARIABLES ===================" | tee -a ${LOGFILE}
env 2>&1 | tee -a ${LOGFILE}
echo "============================================================" | tee -a ${LOGFILE}


# See https://github.com/mtake/trl/blob/main/trl/scripts/dpo.py
cmd="${ENV}accelerate launch --config_file ${ACCELERATE_CONFIG}${ACCELERATE_OPT} ${BASENAME}.py --model_name_or_path ${MODEL}"
if [[ -n "${USE_CONFIG}" ]]; then
    cmd="$cmd --config ${DATASET}"
else
    cmd="$cmd --dataset_name ${DATASET}"
fi
cmd="$cmd --output_dir ${OUTPUT_DIR}"
cmd="$cmd --per_device_train_batch_size 1"  # default: 8  # DPO OK for g4hs
#cmd="$cmd --num_train_epochs 1"  # default: 3
cmd="$cmd --save_strategy epoch"  # default: steps
####cmd="$cmd --max_steps 10"  # default: -1 (len(train split) * num_train_epochs)
#cmd="$cmd --save_steps 100"  # default: 500. an integer as steps or a float in range `[0,1)` as ratio of total training steps.
#cmd="$cmd --gradient_accumulation_steps 8"  # default: 1  # DPO OK for g4hs
#cmd="$cmd --report_to trackio"  # default: none, choices: [none, all, trackio, wandb]
#cmd="$cmd --project ${BASENAME}"  # default: huggingface. The name of the project to use for logging. Currently, only used by Trackio.
#cmd="$cmd --learning_rate 5.0e-7"  # default: 1e-06
cmd="$cmd --dtype bfloat16"
cmd="$cmd --bf16 True"
cmd="$cmd --dataset_num_proc 8"
#cmd="$cmd --no_remove_unused_columns"  # default: False
cmd="$cmd --max_length 8192"  # default: 1024  # DPO OK for g418b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1 dataset_name=datasets/retriever_call_train_data.granite4_8b.jsonl, DPO OK for g4130b dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1 config=zragrtrvr.v2.yaml, DPO OK for g4hs dtype=bfloat16 per_device_train_batch_size=1 gradient_accumulation_steps=1 dataset_name=datasets/retriever_call_train_data.granite4_8b.jsonl
#cmd="$cmd --eval_strategy steps"  # default: no  # requires test split
#cmd="$cmd --eval_steps 50"
#cmd="$cmd --per_device_eval_batch_size 1"  # default: 8
echo "$cmd" | tee -a ${LOGFILE}
eval "$cmd" 2>&1 | tee -a ${LOGFILE}

END_TIME="$(${DATE_CMD} +%s)"
END_TIME_STR="$(${DATE_CMD} -d @${END_TIME} +%Y%m%d-%H%M%S)"
echo "XXX DATETIME ${END_TIME_STR}" | tee -a ${LOGFILE}
echo "XXX ELAPSED_SECS $((END_TIME - START_TIME))" | tee -a ${LOGFILE}

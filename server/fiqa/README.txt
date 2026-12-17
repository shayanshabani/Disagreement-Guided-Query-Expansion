GPU JOB FOR A SEARCH EXPERIMENT (FiQA)
======================================
Thank you for running this! It embeds 2 x 57,638 short texts, scores query-document
pairs with public Hugging Face models, and lets a 7B language model (Qwen2.5-7B-Instruct)
write 8 short answers for each of 2 x 648 questions. Everything (Python packages, models, results)
stays inside this folder; no sudo and no changes to the system.

NEEDS   Linux, an NVIDIA GPU with about 20 GB free, Python 3.10+, about 45 GB free disk,
        and internet access (pypi.org, pytorch.org, huggingface.co).

STEPS
1. Copy dgqe_fiqa_server.zip to the server, then:
       unzip dgqe_fiqa_server.zip && cd dgqe_fiqa
2. Check which GPU is free:
       nvidia-smi
3. Start it in the background (CUDA_VISIBLE_DEVICES is the number of the free GPU):
       CUDA_VISIBLE_DEVICES=0 nohup bash run.sh > nohup.txt 2>&1 &
4. Look at the progress whenever you like:
       tail -f nohup.txt          (Ctrl+C only stops looking, not the job)
5. When it prints "ALL DONE", send back the one file
       dgqe_fiqa_outputs.zip
   After that the whole folder can be deleted.

IF SOMETHING GOES WRONG
- Job stopped or server restarted: run step 3 again; finished parts are skipped.
- "out of memory": put smaller batches in front, e.g.
       BATCH=32 GEN_BATCH=2 CUDA_VISIBLE_DEVICES=0 nohup bash run.sh > nohup.txt 2>&1 &
- "PyTorch does not see the GPU": check that the number after CUDA_VISIBLE_DEVICES exists in
  nvidia-smi. If it does, please send nohup.txt and the output of nvidia-smi.
- "ensurepip is not available": the server lacks python3-venv; ask its admin, or run inside
  a conda environment with Python 3.12.
- "CHECK FAILED" or anything else: please send nohup.txt.

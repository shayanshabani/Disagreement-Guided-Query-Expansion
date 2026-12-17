SECOND GPU JOB: LLM BASELINES (CSQE and LLM-PRF)
================================================
Thank you again! This runs Qwen2.5-7B-Instruct (a public Hugging Face model) on about
20,000 prompts with vLLM. Everything stays in this folder; no sudo, nothing system-wide.
If the folder of the first job (dgqe_fiqa) is next to this one, its downloaded models are
reused.

NEEDS   Linux, an NVIDIA GPU with at least 24 GB that nobody else is using (the job takes
        85% of its memory), Python 3.10 to 3.13, about 30 GB free disk, internet access
        (pypi.org, huggingface.co). Please start it after the first job printed ALL DONE,
        or on a different GPU.

STEPS
1. Copy dgqe_llm_baselines.zip to the server, next to the dgqe_fiqa folder, then:
       unzip dgqe_llm_baselines.zip && cd dgqe_llm
2. Start it (replace 0 with the number of a free GPU from nvidia-smi):
       CUDA_VISIBLE_DEVICES=0 nohup bash run.sh > nohup.txt 2>&1 &
3. Progress:   tail -f nohup.txt      (Ctrl+C only stops looking)
4. When it prints "ALL DONE", send back the one file   dgqe_llm_outputs.zip
   Then the folder can be deleted.

IF SOMETHING GOES WRONG
- Stopped or server restarted: run step 2 again; finished work is kept.
- "vLLM could not start ... continuing with plain Transformers": nothing to do, it keeps
  going, only slower. If you would rather fix vLLM, send me nohup.txt.
- "out of memory" or another job needs part of the GPU: lower the share, e.g.
       GPU_UTIL=0.6 CUDA_VISIBLE_DEVICES=0 nohup bash run.sh > nohup.txt 2>&1 &
- "Python 3.10 to 3.13 is needed": run it inside a conda environment, e.g.
       conda create -y -n dgqe python=3.12 && conda activate dgqe
  and then step 2 (inside that environment).
- "CHECK FAILED" or anything else: please send nohup.txt.

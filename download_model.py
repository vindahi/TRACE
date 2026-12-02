import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
#os.environ["HF_ENDPOINT"] = "https://huggingface.co/"

from datasets import load_dataset
from huggingface_hub import snapshot_download
from tenacity import retry, stop_after_attempt, wait_fixed

token = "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"


@retry(stop=stop_after_attempt(3), wait=wait_fixed(3))
def dl(dataset_name):
  snapshot_download(repo_id=dataset_name, 
                    repo_type="model",
                    local_dir_use_symlinks="false",
                   #cache_dir="D:\\Aexercise\\Kvasir-VQA\\x1\\original_data",
                   cache_dir = "/data/zuoruifan/hf_cache",
                     token=token,local_files_only = False,resume_download=True)

if __name__ == "__main__":

  list = ["OpenGVLab/InternVL3_5-4B"]

  for dataset_name in list:
    dl(dataset_name)
    print(f"Dataset {dataset_name} has been downloaded to ./datasets")
    print("========================================")
    print("========================================")

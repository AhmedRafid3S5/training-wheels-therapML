from huggingface_hub import hf_hub_download

# Downloads to ./data/english_XLSum_v2.0.tar.bz2
file_path = hf_hub_download(
    repo_id="csebuetnlp/xlsum",
    filename="data/english_XLSum_v2.0.tar.bz2",
    repo_type="dataset",
    local_dir="."
)
print(f"Saved to: {file_path}")
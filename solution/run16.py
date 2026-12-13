"""Launch from a fresh extracted solution folder with train, val and test in its parent."""
import hashlib,sys,subprocess
from pathlib import Path
from huggingface_hub import snapshot_download
here=Path(__file__).resolve().parent
def run():
    path=here/'e5'
    snapshot_download('intfloat/multilingual-e5-large',revision='3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3',
        allow_patterns=['config.json','model.safetensors','tokenizer.json'],local_dir=path)
    with (path/'model.safetensors').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='020afdebf2762b29fcaf286629a96c3b3b65af241f6a08226b1cfee60a21def6'
    for s in ['solve_v10.py','preprocess18.py','trainE5.py','trainFocus15.py','solve_v16.py']:
        subprocess.run([sys.executable,'-B',s],cwd=here,check=True)
if __name__=='__main__':run()

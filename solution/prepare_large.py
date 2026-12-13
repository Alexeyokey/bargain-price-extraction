from prepare_model import main as fetch, MODEL_DIR, FILES
from hashlib import sha256

ASSETS = {
    "config.json": "2C24DDA5BFF58A7BBAD2DAE60B535FB53BB59FFD1F6EDD3DE3585BBDC1080EDA",
    "special_tokens_map.json": "5AA43C2F985A25296D5A5CE621C2F77376CA8091A47993C492FD5460B895B140",
    "tokenizer_config.json": "F0D101F86F05237E2F71E485B276176ED4C0F8FD7685C061A8CE0B5DA0BF5EF8",
    "vocab.txt": "189232376BA417380B406E033AD765D95FACEC44DEC865313ECA4F5F2890C7B8",
}


def main():
    fetch(MODEL_DIR.parent / "labse",
          "https://huggingface.co/sergeyzh/LaBSE-ru-turbo/resolve/055975b9638dd075bec75500321f57bc36cb1f4d/",
          [name for name in FILES if name != "tokenizer.json"],
          "600D3B4CC3176F6010DDEFF239DC8F0AAC94F0EB63FB7D99D8F902C94D1FE597")
    for name, digest in ASSETS.items():
        if sha256((MODEL_DIR.parent / "labse" / name).read_bytes()).hexdigest().upper() != digest:
            raise ValueError(f"Unexpected LaBSE asset in ../labse/{name}")


if __name__ == "__main__":
    main()

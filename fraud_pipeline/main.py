from .config import Config
from .train import run

def main():
    cfg = Config()
    run(cfg)

if __name__ == "__main__":
    main()

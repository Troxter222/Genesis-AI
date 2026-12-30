from .config import load_config


def main():
    config = load_config()
    print(f"{config['experiment']['name']} — valid configuration")


if __name__ == "__main__":
    main()

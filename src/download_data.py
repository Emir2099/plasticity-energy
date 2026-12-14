"""Downloads the four files of MNIST or Fashion-MNIST (same file names and format) and checks their MD5 sums.
    python3 src/download_data.py mnist data/mnist
    python3 src/download_data.py fashion-mnist data/fashion-mnist
Needs internet access, about 11 MB for MNIST and 30 MB for Fashion-MNIST. Every mirror of a file is tried in turn and a download is kept only if its MD5
sum matches. Keep the two data sets in separate folders: the scripts read the four file names from one folder.
Fashion-MNIST: Xiao, Rasul and Vollgraf, arXiv:1708.07747 (https://github.com/zalandoresearch/fashion-mnist).
MNIST: LeCun, Bottou, Bengio and Haffner, Proc. IEEE 86, 2278 (1998) (https://yann.lecun.org/exdb/mnist/ is often offline, so mirrors are used)."""
import hashlib
import os
import sys
import urllib.request

FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
SETS = {
    "mnist": {
        "md5": dict(zip(FILES, ("f68b3c2dcbeaaa9fbdd348bbdeb94873", "d53e105ee54ea40749a09fcbcd1e9432",
                                "9fb629c4189551a2d022fa330f9573f3", "ec29112dd5afa0611ce80d1b7f02629c"))),
        "mirrors": ("https://ossci-datasets.s3.amazonaws.com/mnist/",
                    "https://storage.googleapis.com/cvdf-datasets/mnist/",
                    "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/"),
    },
    "fashion-mnist": {
        "md5": dict(zip(FILES, ("8d4fb7e6c68d591d4c3dfef9ec88bf0d", "25c81989df183df01b3e8a0aad5dffbe",
                                "bef4ecab320f06d8554ea6380940ec79", "bb300cfdad3c16e7a12a480ee83cd310"))),
        "mirrors": ("https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",),
    },
}


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in SETS:
        sys.exit(__doc__)
    spec, out = SETS[sys.argv[1]], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for name in FILES:
        path = os.path.join(out, name)
        if not (os.path.exists(path) and md5(path) == spec["md5"][name]):
            for base in spec["mirrors"]:
                try:
                    print(f"downloading {name} from {base}", flush=True)
                    urllib.request.urlretrieve(base + name, path)
                except OSError as e:
                    print(f"  failed: {e}")
                    continue
                if md5(path) == spec["md5"][name]:
                    break
                print("  wrong MD5 sum, trying the next mirror")
        ok = os.path.exists(path) and md5(path) == spec["md5"][name]
        print(f"{name}: {'OK' if ok else 'MISSING OR WRONG MD5'}")
        if not ok:
            sys.exit(1)
    print("all four files are in", os.path.abspath(out))


if __name__ == "__main__":
    main()

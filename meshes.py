from pathlib import Path
import urllib.request, concurrent.futures, hashlib
from kinematics import tree, D

root = "https://raw.githubusercontent.com/LejuRobotics/kuavo-ros-opensource/main/src/kuavo_assets/models/biped_s49/meshes/"


def get(name):
    f = D / "meshes" / name
    f.parent.mkdir(exist_ok=True)
    for _ in range(3):
        try:
            data = (
                f.read_bytes()
                if f.exists()
                else urllib.request.urlopen(root + name, timeout=35).read()
            )
            assert 84 + 50 * int.from_bytes(data[80:84], "little") == len(data)
            f.write_bytes(data)
            print(name, len(data), flush=True)
            return name, hashlib.sha256(data).hexdigest()
        except Exception as error:
            print(name, str(error), flush=True)
    raise ValueError(name)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        items = list(
            pool.map(
                get,
                [
                    Path(m.get("filename")).name
                    for m in tree.findall(".//visual/geometry/mesh")
                ],
            )
        )
        (D / "mesh_sha256.txt").write_text(
            "".join(h + "  " + n + "\n" for n, h in items)
        )

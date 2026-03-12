import mujoco
import tempfile
from pathlib import Path
from config import MODEL_XML

_SO101_XML = Path("/home/kevin/projects/SO-ARM100/Simulation/SO101/so101_new_calib.xml")
_ASSETS_DIR = _SO101_XML.parent / "assets"


def load_model():
    """Load MuJoCo model, patching so101_new_calib.xml's relative meshdir to absolute."""
    patched_so101 = _SO101_XML.read_text().replace(
        'meshdir="assets"', f'meshdir="{_ASSETS_DIR}"'
    )
    # Scene XML has its own <compiler> removed; only the patched include's compiler remains.
    scene_xml = Path(MODEL_XML).read_text().replace(str(_SO101_XML), "__PATCHED__")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        so101_path = tmp / "so101_new_calib.xml"
        so101_path.write_text(patched_so101)
        scene_xml = scene_xml.replace("__PATCHED__", str(so101_path))
        scene_path = tmp / "scene.xml"
        scene_path.write_text(scene_xml)
        return mujoco.MjModel.from_xml_path(str(scene_path))

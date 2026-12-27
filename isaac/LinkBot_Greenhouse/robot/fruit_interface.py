"""Local normal contact compliance at the fruit skin, separate from whole-fruit radial support."""

import os
from pxr import PhysxSchema as X


def author(material):
    stiffness = float(os.environ.get("LINKBOT_CONTACT_STIFFNESS", "0"))
    if stiffness == 0:
        return
    if not material:
        raise ValueError("Missing fruit material for surface contact")
    api = X.PhysxMaterialAPI.Apply(material)
    api.CreateCompliantContactStiffnessAttr(stiffness)
    api.CreateCompliantContactDampingAttr(
        float(os.environ.get("LINKBOT_CONTACT_DAMPING", "3"))
    )
    api.CreateCompliantContactAccelerationSpringAttr(False)


def canopy(stage):
    if not float(os.environ.get("LINKBOT_CONTACT_STIFFNESS", "0")):
        return
    for fruit in stage.GetPrimAtPath("/World/Crop/SoftFruit").GetChildren():
        author(fruit.GetChild("Surface"))

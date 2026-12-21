"""Print the first EGL device index that initializes (cgroup may hide other GPUs). Prints -1 if none."""

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)

from mujoco.egl import egl_ext as EGL  # noqa: E402

devs = EGL.eglQueryDevicesEXT()
for i, d in enumerate(devs):
    try:
        disp = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, d, None)
        if disp != EGL.EGL_NO_DISPLAY and EGL.eglInitialize(disp, None, None):
            EGL.eglTerminate(disp)
            print(i)
            break
    except Exception:  # noqa: BLE001
        continue
else:
    print(-1)

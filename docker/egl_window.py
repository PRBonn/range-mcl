#!/usr/bin/env python3
"""Headless replacement for map_renderer.OffscreenWindow: an EGL context instead of a hidden GLFW window.

The authors' OffscreenWindow needs an X display (upstream issue #5). All their rendering goes to framebuffer
objects, so any OpenGL context is enough. Set PYOPENGL_PLATFORM=egl before OpenGL is imported.
"""
import ctypes
import os

import OpenGL.EGL as egl
import OpenGL.GL as gl

CONFIG = [egl.EGL_SURFACE_TYPE, egl.EGL_PBUFFER_BIT, egl.EGL_RENDERABLE_TYPE, egl.EGL_OPENGL_BIT,
          egl.EGL_RED_SIZE, 8, egl.EGL_GREEN_SIZE, 8, egl.EGL_BLUE_SIZE, 8, egl.EGL_DEPTH_SIZE, 24, egl.EGL_NONE]


def _attributes(values):
    return (egl.EGLint * len(values))(*values)


def _open_display():
    """Default display first (NVIDIA), then Mesa without a window system (software rendering)."""
    major, minor = egl.EGLint(), egl.EGLint()
    error = None
    for platform in (None, "surfaceless"):
        if platform:
            os.environ["EGL_PLATFORM"] = platform
        try:
            display = egl.eglGetDisplay(egl.EGL_DEFAULT_DISPLAY)
            if display and egl.eglInitialize(display, ctypes.byref(major), ctypes.byref(minor)):
                return display
        except egl.EGLError as exc:
            error = exc
    raise RuntimeError("no EGL display could be initialised: %s" % error)


class OffscreenWindow:
    """Same constructor as the authors' class."""

    def __init__(self, init_glfw=True, show=False):
        del init_glfw, show
        self._display = _open_display()
        config, count = egl.EGLConfig(), egl.EGLint()
        egl.eglChooseConfig(self._display, _attributes(CONFIG), ctypes.byref(config), 1, ctypes.byref(count))
        if count.value < 1:
            raise RuntimeError("no EGL config with desktop OpenGL")
        egl.eglBindAPI(egl.EGL_OPENGL_API)
        size = _attributes([egl.EGL_WIDTH, 640, egl.EGL_HEIGHT, 480, egl.EGL_NONE])
        self._surface = egl.eglCreatePbufferSurface(self._display, config, size)
        self._context = egl.eglCreateContext(self._display, config, egl.EGL_NO_CONTEXT, None)
        egl.eglMakeCurrent(self._display, self._surface, self._surface, self._context)
        print("OpenGL renderer:", gl.glGetString(gl.GL_RENDERER).decode(), "|",
              gl.glGetString(gl.GL_VERSION).decode(), flush=True)

    @property
    def glfw_window(self):
        return None

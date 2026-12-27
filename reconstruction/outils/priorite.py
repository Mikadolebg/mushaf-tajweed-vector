"""Processus de fond : un seul fil de calcul, et une priorité inférieure à la normale pour laisser passer les autres programmes."""
import ctypes
import sys
import cv2

INFERIEURE = 0x4000         # BELOW_NORMAL_PRIORITY_CLASS


def ceder():
    """Baisse la priorité de ce processus."""
    if sys.platform == "win32":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), INFERIEURE)


def discret():
    cv2.setNumThreads(1)
    ceder()

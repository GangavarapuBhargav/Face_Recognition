import os
import subprocess
import platform


def open_chrome():
    system = platform.system()

    if system == "Darwin":  # ✅ macOS
        subprocess.Popen(["open", "-a", "Google Chrome"])
        return True

    elif system == "Linux":
        # ✅ Try common Linux chrome commands
        for cmd in ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"]:
            try:
                if subprocess.call(["which", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0:
                    subprocess.Popen([cmd])
                    return True
            except Exception:
                pass
        return False

    elif system == "Windows":
        os.system("start chrome")
        return True

    return False

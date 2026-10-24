import tkinter as tk
import subprocess
import sys


# Use the same Python interpreter from the virtual environment
python_path = sys.executable


# =========================================================
# REGISTER STUDENT
# =========================================================

def register_student():
    subprocess.run([python_path, "register_student.py"])


# =========================================================
# TRAIN MODEL
# =========================================================

def train_model():
    subprocess.run([python_path, "train_model.py"])


# =========================================================
# START ATTENDANCE
# =========================================================

def start_attendance():
    subprocess.run([python_path, "recognize_attendance.py"])


# =========================================================
# OPEN DASHBOARD
# =========================================================

def open_dashboard():
    subprocess.Popen([python_path, "dashboard.py"])


# =========================================================
# MAIN WINDOW
# =========================================================

window = tk.Tk()

window.title("AI Smart Attendance")

window.geometry("1600x800")


# =========================================================
# TITLE
# =========================================================

title = tk.Label(
    window,
    text="AI Smart Attendance",
    font=("Arial", 26, "bold")
)

title.pack(pady=60)


# =========================================================
# REGISTER BUTTON
# =========================================================

register_btn = tk.Button(
    window,
    text="Register Student",
    font=("Arial", 12),
    width=60,
    height=3,
    command=register_student
)

register_btn.pack(pady=20)


# =========================================================
# TRAIN BUTTON
# =========================================================

train_btn = tk.Button(
    window,
    text="Train Model",
    font=("Arial", 12),
    width=60,
    height=3,
    command=train_model
)

train_btn.pack(pady=20)


# =========================================================
# ATTENDANCE BUTTON
# =========================================================

attendance_btn = tk.Button(
    window,
    text="Start Attendance",
    font=("Arial", 12),
    width=60,
    height=3,
    command=start_attendance
)

attendance_btn.pack(pady=20)


# =========================================================
# DASHBOARD BUTTON
# =========================================================

dashboard_btn = tk.Button(
    window,
    text="View Dashboard",
    font=("Arial", 12),
    width=60,
    height=3,
    command=open_dashboard
)

dashboard_btn.pack(pady=20)


# =========================================================
# EXIT BUTTON
# =========================================================

exit_btn = tk.Button(
    window,
    text="Exit",
    font=("Arial", 12),
    width=60,
    height=3,
    command=window.destroy
)

exit_btn.pack(pady=20)


# =========================================================
# START APPLICATION
# =========================================================

window.mainloop()
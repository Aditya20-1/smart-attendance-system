import tkinter as tk
from tkinter import ttk
import sqlite3


# =========================================================
# DATABASE
# =========================================================

DB_NAME = "attendance.db"


# =========================================================
# GET ATTENDANCE DATA
# =========================================================

def load_attendance():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    query = """
        SELECT
            students.name,
            attendance.date,
            attendance.time,
            attendance.status,
            attendance.confidence,
            attendance.session_id
        FROM attendance
        JOIN students
            ON attendance.student_id = students.id
        ORDER BY attendance.date DESC,
                 attendance.time DESC
    """

    cursor.execute(query)

    records = cursor.fetchall()

    conn.close()

    return records


# =========================================================
# CALCULATE STATISTICS
# =========================================================

def calculate_statistics():

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    # Total students
    cursor.execute(
        "SELECT COUNT(*) FROM students"
    )

    total_students = cursor.fetchone()[0]


    # Total present records
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM attendance
        WHERE status = 'Present'
        """
    )

    total_present = cursor.fetchone()[0]


    # Total absent records
    cursor.execute(
        """
        SELECT COUNT(*)
        FROM attendance
        WHERE status = 'Absent'
        """
    )

    total_absent = cursor.fetchone()[0]


    # Total sessions
    cursor.execute(
        "SELECT COUNT(*) FROM attendance_sessions"
    )

    total_sessions = cursor.fetchone()[0]


    conn.close()


    # Overall attendance percentage
    total_records = total_present + total_absent

    if total_records > 0:

        attendance_percentage = (
            total_present / total_records
        ) * 100

    else:

        attendance_percentage = 0


    return (
        total_students,
        total_present,
        total_absent,
        total_sessions,
        attendance_percentage
    )


# =========================================================
# REFRESH DASHBOARD
# =========================================================

def refresh_dashboard():

    # Clear table
    for item in attendance_table.get_children():

        attendance_table.delete(item)


    # Load records
    records = load_attendance()


    # Add records to table
    for record in records:

        name, date, time, status, confidence, session_id = record


        if confidence is not None:

            confidence_display = (
                f"{confidence:.2f}%"
            )

        else:

            confidence_display = "-"


        attendance_table.insert(
            "",
            "end",
            values=(
                session_id,
                name,
                date,
                time,
                status,
                confidence_display
            )
        )


    # Statistics
    (
        total_students,
        total_present,
        total_absent,
        total_sessions,
        attendance_percentage
    ) = calculate_statistics()


    total_students_label.config(
        text=f"Students\n{total_students}"
    )

    total_present_label.config(
        text=f"Present\n{total_present}"
    )

    total_absent_label.config(
        text=f"Absent\n{total_absent}"
    )

    total_sessions_label.config(
        text=f"Sessions\n{total_sessions}"
    )

    percentage_label.config(
        text=f"Overall Attendance\n"
             f"{attendance_percentage:.2f}%"
    )


# =========================================================
# MAIN WINDOW
# =========================================================

window = tk.Tk()

window.title(
    "AI Smart Attendance - Dashboard"
)

window.geometry(
    "1200x700"
)

window.minsize(
    1000,
    600
)


# =========================================================
# TITLE
# =========================================================

title = tk.Label(
    window,
    text="AI Smart Attendance Dashboard",
    font=("Arial", 26, "bold")
)

title.pack(
    pady=25
)


# =========================================================
# STATISTICS FRAME
# =========================================================

stats_frame = tk.Frame(window)

stats_frame.pack(
    pady=10
)


# ---------------------------------------------------------
# Total Students
# ---------------------------------------------------------

total_students_label = tk.Label(
    stats_frame,
    text="Students\n0",
    font=("Arial", 16, "bold"),
    width=18,
    height=3,
    relief="ridge"
)

total_students_label.grid(
    row=0,
    column=0,
    padx=10
)


# ---------------------------------------------------------
# Present
# ---------------------------------------------------------

total_present_label = tk.Label(
    stats_frame,
    text="Present\n0",
    font=("Arial", 16, "bold"),
    width=18,
    height=3,
    relief="ridge"
)

total_present_label.grid(
    row=0,
    column=1,
    padx=10
)


# ---------------------------------------------------------
# Absent
# ---------------------------------------------------------

total_absent_label = tk.Label(
    stats_frame,
    text="Absent\n0",
    font=("Arial", 16, "bold"),
    width=18,
    height=3,
    relief="ridge"
)

total_absent_label.grid(
    row=0,
    column=2,
    padx=10
)


# ---------------------------------------------------------
# Sessions
# ---------------------------------------------------------

total_sessions_label = tk.Label(
    stats_frame,
    text="Sessions\n0",
    font=("Arial", 16, "bold"),
    width=18,
    height=3,
    relief="ridge"
)

total_sessions_label.grid(
    row=0,
    column=3,
    padx=10
)


# =========================================================
# ATTENDANCE PERCENTAGE
# =========================================================

percentage_label = tk.Label(
    window,
    text="Overall Attendance\n0%",
    font=("Arial", 18, "bold")
)

percentage_label.pack(
    pady=15
)


# =========================================================
# TABLE FRAME
# =========================================================

table_frame = tk.Frame(window)

table_frame.pack(
    fill="both",
    expand=True,
    padx=30,
    pady=10
)


# =========================================================
# SCROLLBAR
# =========================================================

scrollbar = ttk.Scrollbar(
    table_frame,
    orient="vertical"
)

scrollbar.pack(
    side="right",
    fill="y"
)


# =========================================================
# ATTENDANCE TABLE
# =========================================================

columns = (
    "Session",
    "Name",
    "Date",
    "Time",
    "Status",
    "Confidence"
)


attendance_table = ttk.Treeview(
    table_frame,
    columns=columns,
    show="headings",
    yscrollcommand=scrollbar.set
)


scrollbar.config(
    command=attendance_table.yview
)


# =========================================================
# COLUMN HEADINGS
# =========================================================

for column in columns:

    attendance_table.heading(
        column,
        text=column
    )


# =========================================================
# COLUMN WIDTHS
# =========================================================

attendance_table.column(
    "Session",
    width=80,
    anchor="center"
)

attendance_table.column(
    "Name",
    width=180,
    anchor="center"
)

attendance_table.column(
    "Date",
    width=150,
    anchor="center"
)

attendance_table.column(
    "Time",
    width=150,
    anchor="center"
)

attendance_table.column(
    "Status",
    width=120,
    anchor="center"
)

attendance_table.column(
    "Confidence",
    width=130,
    anchor="center"
)


attendance_table.pack(
    fill="both",
    expand=True
)


# =========================================================
# BUTTON FRAME
# =========================================================

button_frame = tk.Frame(window)

button_frame.pack(
    pady=15
)


# =========================================================
# REFRESH BUTTON
# =========================================================

refresh_button = tk.Button(
    button_frame,
    text="Refresh Dashboard",
    font=("Arial", 12),
    width=20,
    height=2,
    command=refresh_dashboard
)

refresh_button.grid(
    row=0,
    column=0,
    padx=10
)


# =========================================================
# CLOSE BUTTON
# =========================================================

close_button = tk.Button(
    button_frame,
    text="Close",
    font=("Arial", 12),
    width=20,
    height=2,
    command=window.destroy
)

close_button.grid(
    row=0,
    column=1,
    padx=10
)


# =========================================================
# INITIAL LOAD
# =========================================================

refresh_dashboard()


# =========================================================
# START GUI
# =========================================================

window.mainloop()
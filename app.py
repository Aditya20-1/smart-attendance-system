from flask import Flask, render_template, jsonify
import sqlite3
import subprocess
import sys
import os
import threading
import time


# =========================================================
# FLASK APPLICATION
# =========================================================

app = Flask(__name__)

DB_NAME = "attendance.db"
RECOGNITION_SCRIPT = "recognize_attendance.py"


# =========================================================
# ATTENDANCE PROCESS CONTROL
# =========================================================

attendance_process = None
process_lock = threading.Lock()


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn


# =========================================================
# CHECK ATTENDANCE PROCESS
# =========================================================

def is_attendance_running():

    global attendance_process

    with process_lock:

        if attendance_process is None:
            return False

        if attendance_process.poll() is None:
            return True

        attendance_process = None
        return False


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def dashboard():

    conn = get_db_connection()

    # -----------------------------------------------------
    # Total students
    # -----------------------------------------------------

    total_students = conn.execute(
        """
        SELECT COUNT(*) AS count
        FROM students
        """
    ).fetchone()["count"]


    # -----------------------------------------------------
    # Total sessions
    # -----------------------------------------------------

    total_sessions = conn.execute(
        """
        SELECT COUNT(*) AS count
        FROM attendance_sessions
        """
    ).fetchone()["count"]


    # -----------------------------------------------------
    # Latest session
    # -----------------------------------------------------

    latest_session = conn.execute(
        """
        SELECT id, date, start_time
        FROM attendance_sessions
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()


    present_today = 0
    absent_today = 0

    latest_session_id = None
    latest_session_date = None
    latest_session_time = None


    if latest_session:

        latest_session_id = latest_session["id"]
        latest_session_date = latest_session["date"]
        latest_session_time = latest_session["start_time"]


        # -------------------------------------------------
        # Present in latest session
        # -------------------------------------------------

        present_today = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE session_id = ?
            AND status = 'Present'
            """,
            (latest_session_id,)
        ).fetchone()[0]


        # -------------------------------------------------
        # Absent in latest session
        # -------------------------------------------------

        absent_today = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE session_id = ?
            AND status = 'Absent'
            """,
            (latest_session_id,)
        ).fetchone()[0]


    # -----------------------------------------------------
    # Latest-session attendance
    # -----------------------------------------------------

    attendance_records = []

    if latest_session_id:

        rows = conn.execute(
            """
            SELECT
                attendance.id,
                students.name,
                attendance.date,
                attendance.time,
                attendance.status,
                attendance.confidence,
                attendance.anti_spoof_confidence,
                attendance.session_id
            FROM attendance
            INNER JOIN students
                ON attendance.student_id = students.id
            WHERE attendance.session_id = ?
            ORDER BY attendance.id DESC
            """,
            (latest_session_id,)
        ).fetchall()

        attendance_records = rows


    # -----------------------------------------------------
    # Recent sessions
    # -----------------------------------------------------

    recent_sessions = conn.execute(
        """
        SELECT
            s.id,
            s.date,
            s.start_time,

            COUNT(a.id) AS total_records,

            SUM(
                CASE
                    WHEN a.status = 'Present'
                    THEN 1
                    ELSE 0
                END
            ) AS present_count,

            SUM(
                CASE
                    WHEN a.status = 'Absent'
                    THEN 1
                    ELSE 0
                END
            ) AS absent_count

        FROM attendance_sessions s

        LEFT JOIN attendance a
            ON s.id = a.session_id

        GROUP BY s.id

        ORDER BY s.id DESC

        LIMIT 10
        """
    ).fetchall()


    conn.close()


    return render_template(
        "dashboard.html",

        total_students=total_students,

        present_today=present_today,

        absent_today=absent_today,

        total_sessions=total_sessions,

        latest_session_id=latest_session_id,

        latest_session_date=latest_session_date,

        latest_session_time=latest_session_time,

        attendance_records=attendance_records,

        recent_sessions=recent_sessions,

        attendance_running=is_attendance_running()
    )


# =========================================================
# START ATTENDANCE
# =========================================================

@app.route("/api/attendance/start", methods=["POST"])
def start_attendance():

    global attendance_process

    with process_lock:

        # -------------------------------------------------
        # Prevent duplicate attendance sessions
        # -------------------------------------------------

        if attendance_process is not None:

            if attendance_process.poll() is None:

                return jsonify({
                    "success": False,
                    "message": "Attendance session is already running."
                }), 409

            attendance_process = None


        # -------------------------------------------------
        # Check recognition script
        # -------------------------------------------------

        script_path = os.path.join(
            os.getcwd(),
            RECOGNITION_SCRIPT
        )


        if not os.path.exists(script_path):

            return jsonify({
                "success": False,
                "message": (
                    "recognize_attendance.py was not found."
                )
            }), 404


        # -------------------------------------------------
        # Start recognition program
        # -------------------------------------------------

        try:

            creation_flags = 0

            if os.name == "nt":

                creation_flags = (
                    subprocess.CREATE_NEW_PROCESS_GROUP
                )


            attendance_process = subprocess.Popen(
                [
                    sys.executable,
                    script_path
                ],

                cwd=os.getcwd(),

                creationflags=creation_flags
            )


            # -------------------------------------------------
            # Give process a moment to start
            # -------------------------------------------------

            time.sleep(0.8)


            if attendance_process.poll() is not None:

                attendance_process = None

                return jsonify({
                    "success": False,
                    "message": (
                        "Attendance program started "
                        "but stopped immediately. "
                        "Check the terminal for the error."
                    )
                }), 500


            return jsonify({
                "success": True,
                "message": (
                    "Attendance session started successfully."
                )
            })


        except Exception as e:

            attendance_process = None

            return jsonify({
                "success": False,
                "message": f"Could not start attendance: {str(e)}"
            }), 500


# =========================================================
# ATTENDANCE STATUS
# =========================================================

@app.route("/api/attendance/status")
def attendance_status():

    running = is_attendance_running()


    return jsonify({
        "running": running
    })


# =========================================================
# API - DASHBOARD STATISTICS
# =========================================================

@app.route("/api/stats")
def api_stats():

    conn = get_db_connection()


    total_students = conn.execute(
        """
        SELECT COUNT(*)
        FROM students
        """
    ).fetchone()[0]


    total_sessions = conn.execute(
        """
        SELECT COUNT(*)
        FROM attendance_sessions
        """
    ).fetchone()[0]


    latest_session = conn.execute(
        """
        SELECT id, date, start_time
        FROM attendance_sessions
        ORDER BY id DESC
        LIMIT 1
        """
    ).fetchone()


    present = 0
    absent = 0


    if latest_session:

        present = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE session_id = ?
            AND status = 'Present'
            """,
            (latest_session["id"],)
        ).fetchone()[0]


        absent = conn.execute(
            """
            SELECT COUNT(*)
            FROM attendance
            WHERE session_id = ?
            AND status = 'Absent'
            """,
            (latest_session["id"],)
        ).fetchone()[0]


    conn.close()


    return jsonify({

        "total_students": total_students,

        "present": present,

        "absent": absent,

        "total_sessions": total_sessions,

        "latest_session": (
            latest_session["id"]
            if latest_session
            else None
        ),

        "attendance_running": (
            is_attendance_running()
        )
    })


# =========================================================
# API - ALL STUDENTS
# =========================================================

@app.route("/api/students")
def api_students():

    conn = get_db_connection()


    students = conn.execute(
        """
        SELECT id, name
        FROM students
        ORDER BY name
        """
    ).fetchall()


    conn.close()


    return jsonify([

        {
            "id": student["id"],
            "name": student["name"]
        }

        for student in students

    ])


# =========================================================
# API - ATTENDANCE
# =========================================================

@app.route("/api/attendance")
def api_attendance():

    conn = get_db_connection()


    rows = conn.execute(
        """
        SELECT
            attendance.id,
            students.name,
            attendance.date,
            attendance.time,
            attendance.status,
            attendance.confidence,
            attendance.anti_spoof_confidence,
            attendance.session_id

        FROM attendance

        INNER JOIN students
            ON attendance.student_id = students.id

        ORDER BY attendance.id DESC

        LIMIT 100
        """
    ).fetchall()


    conn.close()


    return jsonify([

        {
            "id": row["id"],
            "student": row["name"],
            "date": row["date"],
            "time": row["time"],
            "status": row["status"],
            "confidence": row["confidence"],
            "anti_spoof_confidence":
                row["anti_spoof_confidence"],
            "session_id": row["session_id"]
        }

        for row in rows

    ])


# =========================================================
# API - SESSIONS
# =========================================================

@app.route("/api/sessions")
def api_sessions():

    conn = get_db_connection()


    rows = conn.execute(
        """
        SELECT
            s.id,
            s.date,
            s.start_time,

            COUNT(a.id) AS total_records,

            SUM(
                CASE
                    WHEN a.status = 'Present'
                    THEN 1
                    ELSE 0
                END
            ) AS present_count,

            SUM(
                CASE
                    WHEN a.status = 'Absent'
                    THEN 1
                    ELSE 0
                END
            ) AS absent_count

        FROM attendance_sessions s

        LEFT JOIN attendance a
            ON s.id = a.session_id

        GROUP BY s.id

        ORDER BY s.id DESC
        """
    ).fetchall()


    conn.close()


    return jsonify([

        {
            "id": row["id"],
            "date": row["date"],
            "start_time": row["start_time"],
            "total_records": row["total_records"],
            "present": row["present_count"] or 0,
            "absent": row["absent_count"] or 0
        }

        for row in rows

    ])


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "running",

        "system": "Smart Attendance System",

        "face_recognition": "Active",

        "anti_spoofing": "MiniFASNetV2",

        "liveness": "Head Movement Challenge",

        "database": "SQLite",

        "attendance_session":
            "Running"
            if is_attendance_running()
            else "Ready"

    })


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    print()

    print("=" * 60)

    print("SMART ATTENDANCE WEB DASHBOARD")

    print("=" * 60)

    print("Dashboard : http://127.0.0.1:5000")

    print("Stats     : http://127.0.0.1:5000/api/stats")

    print("Health    : http://127.0.0.1:5000/health")

    print("=" * 60)

    print()


    app.run(

        host="127.0.0.1",

        port=5000,

        debug=True,

        use_reloader=False

    )
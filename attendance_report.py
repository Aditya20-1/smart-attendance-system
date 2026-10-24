import sqlite3


DB_NAME = "attendance.db"


conn = sqlite3.connect(DB_NAME)
cursor = conn.cursor()


# =========================================================
# GET TOTAL SESSIONS
# =========================================================

cursor.execute(
    "SELECT COUNT(*) FROM attendance_sessions"
)

total_sessions = cursor.fetchone()[0]


print("\n========================================")
print("       ATTENDANCE REPORT")
print("========================================")

print(f"Total Sessions: {total_sessions}")


# =========================================================
# GET ALL STUDENTS
# =========================================================

cursor.execute(
    "SELECT id, name FROM students ORDER BY name"
)

students = cursor.fetchall()


# =========================================================
# STUDENT-WISE REPORT
# =========================================================

for student_id, student_name in students:

    cursor.execute(
        """
        SELECT COUNT(*)
        FROM attendance
        WHERE student_id = ?
        AND status = 'Present'
        """,
        (student_id,)
    )

    present = cursor.fetchone()[0]


    cursor.execute(
        """
        SELECT COUNT(*)
        FROM attendance
        WHERE student_id = ?
        AND status = 'Absent'
        """,
        (student_id,)
    )

    absent = cursor.fetchone()[0]


    if total_sessions > 0:

        percentage = (
            present / total_sessions
        ) * 100

    else:

        percentage = 0


    print("\n----------------------------------------")

    print(f"Student       : {student_name}")
    print(f"Present       : {present}")
    print(f"Absent        : {absent}")
    print(f"Total Sessions: {total_sessions}")
    print(f"Attendance    : {percentage:.2f}%")


print("\n========================================")


conn.close()
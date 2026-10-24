import sqlite3

DB_NAME = "attendance.db"

conn = sqlite3.connect(DB_NAME)
cursor = conn.cursor()

print("Starting attendance session migration...")

# ---------------------------------------------------------
# 1. Create attendance_sessions table
# ---------------------------------------------------------

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    start_time TEXT NOT NULL
)
""")

print("attendance_sessions table created.")


# ---------------------------------------------------------
# 2. Check whether session_id already exists
# ---------------------------------------------------------

columns = cursor.execute(
    "PRAGMA table_info(attendance)"
).fetchall()

column_names = [column[1] for column in columns]


# ---------------------------------------------------------
# 3. Add session_id to attendance table
# ---------------------------------------------------------

if "session_id" not in column_names:

    cursor.execute("""
    ALTER TABLE attendance
    ADD COLUMN session_id INTEGER
    """)

    print("session_id column added to attendance.")

else:

    print("session_id column already exists.")


# ---------------------------------------------------------
# 4. Create a session for existing attendance records
# ---------------------------------------------------------
# This preserves your old attendance records.

existing_dates = cursor.execute("""
SELECT DISTINCT date
FROM attendance
WHERE date IS NOT NULL
""").fetchall()

for row in existing_dates:

    date = row[0]

    # Check if a session already exists for this date
    existing_session = cursor.execute(
        """
        SELECT id
        FROM attendance_sessions
        WHERE date = ?
        ORDER BY id
        LIMIT 1
        """,
        (date,)
    ).fetchone()

    if existing_session:

        session_id = existing_session[0]

    else:

        # Use the earliest attendance time for that date
        time_result = cursor.execute(
            """
            SELECT MIN(time)
            FROM attendance
            WHERE date = ?
            """,
            (date,)
        ).fetchone()

        start_time = time_result[0] or "00:00:00"

        cursor.execute(
            """
            INSERT INTO attendance_sessions
            (date, start_time)
            VALUES (?, ?)
            """,
            (date, start_time)
        )

        session_id = cursor.lastrowid

    # Connect old attendance records to session
    cursor.execute(
        """
        UPDATE attendance
        SET session_id = ?
        WHERE date = ?
        AND session_id IS NULL
        """,
        (session_id, date)
    )


# ---------------------------------------------------------
# Save changes
# ---------------------------------------------------------

conn.commit()


# ---------------------------------------------------------
# Show result
# ---------------------------------------------------------

print("\n========================================")
print("MIGRATION COMPLETED")
print("========================================")

print("\nATTENDANCE SESSIONS:")

sessions = cursor.execute("""
SELECT *
FROM attendance_sessions
ORDER BY id
""").fetchall()

for session in sessions:
    print(session)


print("\nATTENDANCE:")

attendance = cursor.execute("""
SELECT *
FROM attendance
ORDER BY id
""").fetchall()

for record in attendance:
    print(record)


conn.close()

print("\nDatabase updated successfully.")
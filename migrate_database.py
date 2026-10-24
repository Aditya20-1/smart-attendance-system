import sqlite3

DATABASE = "attendance.db"

conn = sqlite3.connect(DATABASE)
cursor = conn.cursor()

print("Starting database migration...")

# --------------------------------------------------
# 1. Add Aditya to students if he doesn't exist
# --------------------------------------------------

cursor.execute("""
INSERT OR IGNORE INTO students (name)
VALUES (?)
""", ("Aditya",))


# --------------------------------------------------
# 2. Create new professional attendance table
# --------------------------------------------------

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT DEFAULT 'Present',
    confidence REAL,
    FOREIGN KEY (student_id) REFERENCES students(id)
)
""")


# --------------------------------------------------
# 3. Copy existing attendance records
# --------------------------------------------------

cursor.execute("""
SELECT name, date, time
FROM attendance
""")

old_records = cursor.fetchall()

for name, date, time in old_records:

    # Find student's ID
    cursor.execute(
        "SELECT id FROM students WHERE name = ?",
        (name,)
    )

    student = cursor.fetchone()

    if student:
        student_id = student[0]

        cursor.execute("""
        INSERT INTO attendance_new
        (student_id, date, time, status)
        VALUES (?, ?, ?, ?)
        """, (
            student_id,
            date,
            time,
            "Present"
        ))

        print(
            f"Migrated: {name} | {date} | {time}"
        )


# --------------------------------------------------
# 4. Remove old attendance table
# --------------------------------------------------

cursor.execute("DROP TABLE attendance")


# --------------------------------------------------
# 5. Rename new table
# --------------------------------------------------

cursor.execute("""
ALTER TABLE attendance_new
RENAME TO attendance
""")


conn.commit()
conn.close()

print("\nDatabase migration completed successfully!")
import sqlite3

DATABASE = "attendance.db"

conn = sqlite3.connect(DATABASE)
cursor = conn.cursor()

# -----------------------------
# Students table
# -----------------------------
cursor.execute("""
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    roll_number TEXT UNIQUE,
    department TEXT,
    year INTEGER,
    semester INTEGER,
    email TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
)
""")

# -----------------------------
# Attendance table
# -----------------------------
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT DEFAULT 'Present',
    confidence REAL,
    FOREIGN KEY (student_id) REFERENCES students(id)
)
""")

conn.commit()
conn.close()

print("Database setup completed successfully!")
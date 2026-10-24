import sqlite3

conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

print("\nTABLES:")
cursor.execute("""
SELECT name
FROM sqlite_master
WHERE type='table'
""")

for table in cursor.fetchall():
    print("-", table[0])

print("\nSTUDENTS:")
cursor.execute("SELECT * FROM students")

for row in cursor.fetchall():
    print(row)

print("\nATTENDANCE:")
cursor.execute("SELECT * FROM attendance")

for row in cursor.fetchall():
    print(row)

conn.close()
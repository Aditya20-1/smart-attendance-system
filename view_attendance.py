import sqlite3

# Connect database
conn = sqlite3.connect("attendance.db")

# Create cursor
cursor = conn.cursor()

# Read all attendance records
cursor.execute("SELECT * FROM attendance")

rows = cursor.fetchall()

# Print records
for row in rows:
    print(row)

# Close database
conn.close()
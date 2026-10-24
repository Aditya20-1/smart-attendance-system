# Smart Attendance System

An AI-powered attendance management system using face recognition, anti-spoofing, Python, Flask, and SQLite.

## Overview

The Smart Attendance System is designed to automate attendance recording using facial recognition. It aims to reduce manual effort and provide a centralized interface for managing students and viewing attendance records.

## Features

- Face recognition for student identification
- Anti-spoofing integration to help detect presentation attacks
- Student registration and face-model training
- Attendance recording and database storage
- Flask-based web dashboard
- SQLite database
- Attendance reports and supporting test scripts

## Technology Stack

- **Language:** Python
- **Computer Vision:** OpenCV, face-recognition
- **Anti-spoofing:** ONNX Runtime and MiniFASNet model integration
- **Backend:** Flask
- **Database:** SQLite
- **Frontend:** HTML, CSS

## Project Structure

```text
Smart_Attendance_System/
├── app.py
├── dashboard.py
├── gui_app.py
├── register_student.py
├── train_model.py
├── recognize_attendance.py
├── attendance_report.py
├── database_setup.py
├── requirements.txt
├── static/
├── templates/
└── .gitignore
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Aditya20-1/smart-attendance-system.git
cd smart-attendance-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

Some face-recognition dependencies may require Windows-specific setup. Follow the relevant package installation instructions if installation fails.

### 4. Configure the project

Prepare the required face dataset and anti-spoofing model files locally. These files are intentionally excluded from version control because they may contain biometric data or large model assets.

### 5. Run the application

The application entry point depends on the workflow you want to run. Check the relevant Python file for its startup instructions before launching it.

## Privacy and Security

- Do not commit real face images, biometric datasets, trained face encodings, attendance databases, credentials, or private model files.
- Use authorized data for testing.
- Review access controls before deploying the system for real users.

## Future Improvements

- Authentication and role-based access control
- Improved liveness verification and recognition evaluation
- Attendance analytics and exportable reports
- Automated testing and structured logging
- REST API and mobile application integration
- Deployment configuration and documentation

## Disclaimer

This is an academic project intended for learning and demonstration. Recognition accuracy and anti-spoofing effectiveness should be evaluated before any real-world deployment.

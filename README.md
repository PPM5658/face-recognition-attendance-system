# Face Attendance System

AI-powered face recognition attendance system
with multi-angle enrollment, IN/OUT tracking,
and a desktop UI.

## Features
- Face recognition using face_recognition + OpenCV
- Eye blink liveness detection
- Hand gesture (thumbs up) for marking LEFT
- Multiple IN/OUT per day supported
- Employee ID tracking
- Auto-redirect when face not recognized
- Desktop UI with 4 screens

## Quick Start

### Run Locally
```
pip install -r requirements.txt
python main.py
```

### Run with Docker
```
docker-compose up --build
```

## Commands
```
python main.py           # Launch UI (default)
python main.py --ui      # Launch UI explicitly
python main.py --test    # Smoke tests only
python main.py --run     # System check only
python main.py --add     # Add employee only
python main.py --attendance  # Attendance only
```

## Project Structure
```
auth_system/
├── main.py
├── config.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── core/
│   ├── pipeline.py
│   ├── state_machine.py
│   ├── system_check.py
│   └── attendance_pipeline.py
├── models/
│   ├── face_model.py
│   └── eye_model.py
├── services/
│   ├── face_service.py
│   ├── eye_service.py
│   ├── enrollment.py
│   ├── add_face.py
│   ├── attendance.py
│   └── employee.py
├── ui/
│   ├── dashboard.py
│   └── screens.py
├── utils/
│   ├── ear.py
│   ├── gaze.py
│   ├── logger.py
│   ├── overlay.py
│   └── smoother.py
├── data/
│   ├── encodings.pkl
│   ├── employees.pkl
│   └── attendance.csv
└── logs/
    └── auth_log.txt
```

## Attendance CSV Format
```
EmployeeID, Name, Date, Time, Status
EMP001, John Smith, 2026-04-03, 09:02:14, IN
EMP001, John Smith, 2026-04-03, 13:00:11, LEFT
EMP001, John Smith, 2026-04-03, 14:05:33, IN
```

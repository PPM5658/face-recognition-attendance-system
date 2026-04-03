import csv
import os
import datetime

from utils.logger import setup_logger

logger = setup_logger(__name__)

ATTENDANCE_FILE = "data/attendance.csv"
COLUMNS = ["EmployeeID", "Name",
           "Date", "Time", "Status"]


def init_attendance_file() -> None:
    """Create attendance CSV, or reset it if the header is missing EmployeeID."""
    os.makedirs("data", exist_ok=True)
    needs_reset = False
    if os.path.exists(ATTENDANCE_FILE):
        try:
            with open(ATTENDANCE_FILE, "r") as f:
                first_line = f.readline()
                if "EmployeeID" not in first_line:
                    needs_reset = True
        except Exception:
            needs_reset = True

    if needs_reset or not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
        logger.info("Attendance file initialised")


def get_today_status(name: str) -> str | None:
    """
    Returns the LAST status for name today.
    Allows multiple IN/OUT entries per day.
    Always returns the most recent status.
    Returns None if no record today.
    """
    today = datetime.date.today().isoformat()
    last_status = None
    try:
        with open(ATTENDANCE_FILE, "r",
                  newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("Name","").lower()
                        == name.lower() and
                        row.get("Date","")
                        == today):
                    last_status = row["Status"]
    except FileNotFoundError:
        pass
    return last_status


def mark_attendance(name: str,
                    status: str = "IN",
                    emp_id: str = "") -> dict:
    """
    Always writes a new row — allows multiple
    IN/OUT entries per day.
    Only blocks writing same status twice IN A ROW.
    Example allowed: IN, LEFT, IN, LEFT
    Example blocked: IN, IN (duplicate consecutive)
    """
    init_attendance_file()
    last_status = get_today_status(name)

    # Block same status twice in a row
    if last_status == status:
        logger.info(
            f"{name} already marked "
            f"{status} — last action")
        return {
            "success": False,
            "name": name,
            "already_marked": True,
            "last_status": last_status,
            "status": status,
            "time": None,
            "date": None,
            "emp_id": emp_id,
        }

    now = datetime.datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    with open(ATTENDANCE_FILE, "a",
              newline="") as f:
        writer = csv.writer(f)
        writer.writerow([emp_id, name,
                         date, time_str,
                         status])

    logger.info(
        f"Marked {status}: {name} "
        f"({emp_id}) at {time_str}")
    return {
        "success": True,
        "name": name,
        "already_marked": False,
        "last_status": last_status,
        "status": status,
        "time": time_str,
        "date": date,
        "emp_id": emp_id,
    }


def get_all_today() -> list:
    """Get all attendance records for today."""
    today = datetime.date.today().isoformat()
    records = []
    try:
        with open(ATTENDANCE_FILE, "r",
                  newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("Date", "") == today:
                    records.append(dict(row))
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"Error reading attendance: {e}")
    return records


def get_today_report() -> list[dict]:
    """Return all attendance rows for today as a list of dicts.

    Returns:
        List of dicts keyed by COLUMNS, filtered to today's date.
        Empty list if the file does not exist or no rows match.
    """
    today = datetime.date.today().isoformat()
    rows = []
    try:
        with open(ATTENDANCE_FILE, "r", newline="") as f:
            for row in csv.DictReader(f):
                if row["Date"] == today:
                    rows.append(dict(row))
    except FileNotFoundError:
        return []
    return rows


def print_today_report() -> None:
    """Print a formatted attendance table for today to the console."""
    today = datetime.date.today().isoformat()
    rows = get_today_report()

    print(f"\n=== Attendance Report: {today} ===")

    if not rows:
        print("No attendance recorded today")
        return

    print(f"{'NAME':<20}{'TIME':<10}{'STATUS'}")
    print("\u2500" * 38)
    for row in rows:
        print(f"{row['Name']:<20}{row['Time']:<10}{row['Status']}")

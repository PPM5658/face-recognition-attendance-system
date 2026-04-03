import pickle
import os

from utils.logger import setup_logger

logger = setup_logger(__name__)

ENCODINGS_PATH = "data/encodings.pkl"
EMPLOYEE_DB_PATH = "data/employees.pkl"


def load_employees() -> dict:
    """Load employee records. Returns {} if not found."""
    try:
        with open(EMPLOYEE_DB_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


def save_employees(employees: dict) -> None:
    """Save employee records to disk."""
    os.makedirs("data", exist_ok=True)
    with open(EMPLOYEE_DB_PATH, "wb") as f:
        pickle.dump(employees, f)


def employee_exists(name: str, emp_id: str) -> dict:
    """
    Check if employee already registered.
    Returns:
    {
      "exists": bool,
      "reason": str,   (why it exists)
      "matched_by": str  ("id" | "name" | "face" | None)
    }
    """
    employees = load_employees()

    # Check by ID
    if emp_id in employees:
        return {
            "exists": True,
            "reason": f"Employee ID {emp_id} already "
                      f"registered as "
                      f"{employees[emp_id]['name']}",
            "matched_by": "id"
        }

    # Check by name (case insensitive)
    for eid, data in employees.items():
        if data["name"].lower() == name.lower():
            return {
                "exists": True,
                "reason": f"Name '{name}' already "
                          f"registered with ID {eid}",
                "matched_by": "name"
            }

    # Check face encoding exists in pkl
    try:
        with open(ENCODINGS_PATH, "rb") as f:
            encodings = pickle.load(f)
        if name in encodings:
            return {
                "exists": True,
                "reason": f"Face encoding for '{name}'"
                          f" already exists",
                "matched_by": "face"
            }
    except Exception:
        pass

    return {
        "exists": False,
        "reason": None,
        "matched_by": None
    }


def register_employee(name: str, emp_id: str) -> bool:
    """
    Add employee record after face capture.
    Returns True on success.
    """
    employees = load_employees()
    employees[emp_id] = {
        "name": name,
        "id": emp_id
    }
    save_employees(employees)
    logger.info(f"Registered employee: "
                f"{name} ({emp_id})")
    return True


def get_all_employees() -> list[dict]:
    """Return list of all employee dicts."""
    return list(load_employees().values())


def get_employee_by_name(name: str) -> dict | None:
    """Find employee record by name."""
    employees = load_employees()
    for data in employees.values():
        if data["name"].lower() == name.lower():
            return data
    return None

import datetime
import csv
import os

# ------------------------------------------------------------------
# Severity mapping — which attack type gets which severity label
# ------------------------------------------------------------------
SEVERITY_MAP = {
    "Normal" : "None",
    "Probe"  : "Low",
    "DoS"    : "Medium",
    "R2L"    : "High",
}

# ------------------------------------------------------------------
# Response mapping — what action to take at each severity level
# ------------------------------------------------------------------
RESPONSE_MAP = {
    "None"   : "No Action",
    "Low"    : "Monitoring — log and observe traffic",
    "Medium" : "Alert — notify security team immediately",
    "High"   : "Container Isolation — pause and stop container",
}

# ------------------------------------------------------------------
# Colour codes for terminal output (makes the output easier to read)
# ------------------------------------------------------------------
COLOUR = {
    "None"  : "\033[92m",   # Green
    "Low"   : "\033[93m",   # Yellow
    "Medium": "\033[33m",   # Orange
    "High"  : "\033[91m",   # Red
    "RESET" : "\033[0m",
}

LOG_FILE = "detection_log.csv"


# ------------------------------------------------------------------
# Docker Integration
# ------------------------------------------------------------------
def pause_container(container_id):
    """
    Send SIGSTOP to all processes inside the container.
    The container is frozen but its state is preserved in memory.
    """
    try:
        import docker
        client    = docker.from_env()
        container = client.containers.get(container_id)
        container.pause()
        print(f"  [DOCKER] Container {container_id[:12]}... PAUSED")
        return True
    except ImportError:
        print(f"  [DOCKER SIMULATION] pause({container_id})")
        return True
    except Exception as e:
        print(f"  [DOCKER ERROR] Could not pause container: {e}")
        return False


def stop_container(container_id, timeout=10):
    """
    Send SIGTERM to the container, then SIGKILL after timeout seconds.
    This terminates all processes and stops the container.
    """
    try:
        import docker
        client    = docker.from_env()
        container = client.containers.get(container_id)
        container.stop(timeout=timeout)
        print(f"  [DOCKER] Container {container_id[:12]}... STOPPED")
        return True
    except ImportError:
        print(f"  [DOCKER SIMULATION] stop({container_id})")
        return True
    except Exception as e:
        print(f"  [DOCKER ERROR] Could not stop container: {e}")
        return False


def isolate_container(container_id):
    """
    Full isolation: pause first to freeze the container instantly,
    then stop it to release its resources.
    Used only for HIGH severity (R2L) attacks.
    """
    print(f"\n  [ISOLATE] Initiating container isolation for: {container_id}")
    paused  = pause_container(container_id)
    stopped = stop_container(container_id)
    if paused and stopped:
        print(f"  [ISOLATE] Container successfully isolated.")
        return True
    else:
        print(f"  [ISOLATE] Isolation incomplete — manual intervention required!")
        return False


# ------------------------------------------------------------------
# Main detection handler
# ------------------------------------------------------------------
def handle_detection(prediction, container_id=None):
    """
    Given a model prediction, determine severity, print a response
    summary, trigger Docker actions if needed, and log the event.

    Parameters
    ----------
    prediction   : string — one of Normal / Probe / DoS / R2L
    container_id : optional Docker container ID to act on

    Returns
    -------
    severity : string
    action   : string
    """
    severity = SEVERITY_MAP.get(prediction, "High")
    action   = RESPONSE_MAP.get(severity, "Container Isolation")
    colour   = COLOUR.get(severity, COLOUR["RESET"])
    reset    = COLOUR["RESET"]
    ts       = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print the detection event to the terminal
    print(f"\n{'─' * 50}")
    print(f"  Timestamp  : {ts}")
    print(f"  Detection  : {colour}{prediction}{reset}")
    print(f"  Severity   : {colour}{severity}{reset}")
    print(f"  Response   : {action}")
    print(f"{'─' * 50}")

    # Execute the response action
    if severity == "None":
        pass  # Normal traffic — do nothing
    elif severity == "Low":
        print("  [ACTION] Enhanced monitoring activated.")
    elif severity == "Medium":
        print("  [ACTION] Security team alerted! Logging DoS traffic.")
    elif severity == "High":
        if container_id:
            isolate_container(container_id)
        else:
            print("  [ACTION] HIGH SEVERITY — no container_id set, logging only.")

    # Append this event to the CSV log
    _log_event(ts, prediction, severity, action, container_id or "N/A")

    return severity, action


# ------------------------------------------------------------------
# CSV event logger
# ------------------------------------------------------------------
def _log_event(timestamp, prediction, severity, action, container_id):
    """Append a single detection event to the log CSV."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "prediction",
                             "severity", "action", "container_id"])
        writer.writerow([timestamp, prediction, severity, action, container_id])


def load_event_log():
    """Load the detection log as a list of dicts (for the dashboard)."""
    if not os.path.isfile(LOG_FILE):
        return []
    with open(LOG_FILE, "r") as f:
        reader = csv.DictReader(f)
        return list(reader)
